//! Machinery shared by every SCF flavour.
//!
//! RHF, UHF, and ROHF differ only in how they build a Fock matrix and how they
//! occupy orbitals. Everything before and around that — integrals,
//! orthogonalization, the convergence measure, the density from a set of
//! coefficients — is identical, and lives here so the three drivers cannot drift
//! apart in the parts that are supposed to be the same.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::df;
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator, Repulsion, Screening};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::operator::OneBody;

use crate::guess::InitialGuess;
use crate::levelshift;
use crate::soscf::{SecondOrderSettings, SoftModeSettings};
use crate::stability::StabilitySettings;

pub(crate) mod occupation;
pub use occupation::workspace_bytes as final_orbital_workspace_bytes;

/// Convergence and iteration controls, shared by all SCF flavours.
///
/// Every field is a documented default with a stated effect direction, because
/// the method card is required to read these values from the code rather
/// than restate them.
#[derive(Debug, Clone, Copy)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches of one SCF: what is kept, and how the iteration starts"
)]
pub struct ScfSettings {
    /// Convergence threshold on the DIIS error norm `‖FPS − SPF‖`.
    pub convergence: f64,
    /// Maximum iterations before [`QError::ScfNoConvergence`].
    pub max_iterations: u32,
    /// Overlap eigenvalues below this are treated as linear dependencies.
    pub linear_dependency_threshold: f64,
    /// Number of error vectors retained by DIIS.
    pub diis_space: usize,
    /// A uniform external electric field, in atomic units (`E_h / (e·a₀)`).
    ///
    /// Zero by default, and the whole SCF is unchanged when it is: the core
    /// Hamiltonian gains `Σ_k F_k ⟨μ|r_k|ν⟩` and the nuclear term `−F·μ_nuc`,
    /// both identically zero at zero field, so a job that never asks for one
    /// produces the number it produced before this existed.
    ///
    /// The sign is fixed by the energy of a charge in a field, `U = −q F·r`:
    /// an electron carries `q = −1` in atomic units, so its one-electron term
    /// is `+F·r`, and the total becomes `E(F) = E₀ − F·μ`. Getting this
    /// backwards would give a polarizability of the right magnitude and the
    /// wrong sign, which is why the two halves are written from the same
    /// expression rather than from two recollections of it.
    ///
    /// This is what makes a finite-field property possible at all
    /// (`qemicore_props::polarizability`). It is deliberately *not* part of
    /// `ScfSettings::default()`'s meaning as a user-facing knob — nothing in a
    /// job spec sets a field directly; a property driver sets it, six times,
    /// and reports a derivative.
    pub electric_field: [f64; 3],
    /// Which initial guess seeds the iteration.
    ///
    /// Not cosmetic: it selects *which* stationary point the SCF converges to.
    /// See the note on [`crate::guess`].
    pub guess: InitialGuess,
    /// Level shift applied to virtual orbitals, in Hartree. `0` disables it.
    ///
    /// Off by default. It damps every step, including the ones near convergence
    /// that do not need damping, so it costs iterations on systems that were
    /// converging anyway. See [`crate::levelshift`] for why it does not move the
    /// converged answer.
    pub level_shift: f64,
    /// Second-order (Newton) SCF controls. See [`crate::soscf`].
    pub second_order: SecondOrderSettings,
    /// Soft-mode deflation of the second-order rescue's Newton steps, once
    /// one is truncated ([`crate::soscf::SoftModes`]). Beside
    /// `second_order` rather than inside it so that callers which spell
    /// that struct out field by field keep compiling; it belongs to the same
    /// rescue and changes nothing on a run DIIS converges.
    pub soft_modes: SoftModeSettings,
    /// Stability-analysis controls. See [`crate::stability`].
    pub stability: StabilitySettings,
    /// Hand the dense two-electron integrals back on the result instead of
    /// dropping them, so a consumer that runs after the SCF — MP2, a
    /// factorization, a resource estimate — reads the array the SCF already
    /// built rather than rebuilding it. Not part of a job's identity: it
    /// changes nothing about the answer, only what is kept. A fitted tensor
    /// is never handed back this way — the result's `eri` stays `None` and a
    /// consumer that needs the exact array builds it — so approximate
    /// integrals are never read as exact ones.
    pub keep_integrals: bool,
    /// Keep the density-fitted tensor and the fitting metric's inverse root
    /// on the result (`RhfResult::fit`, `UhfResult::fit`) when the Fock
    /// builds are fitted: what the analytic gradient of the fitted energy is
    /// assembled from ([`qemicore_ints::df_gradient`]), so a gradient taken
    /// on this state neither evaluates the three-centre integrals nor
    /// diagonalises the metric a second time. Off by default: the tensor is
    /// the largest array a fitted SCF holds, and a result that keeps it holds
    /// it for as long as the result lives.
    pub keep_fit: bool,
    /// How the two-electron part of the Fock matrix is built: from the exact
    /// dense integrals, or from a density-fitted tensor. See [`FockBuild`].
    ///
    /// Part of a job's identity: the two are different Hamiltonians.
    pub fock: FockBuild,
    /// Take a term's warm-up route (`FockContribution::warmup`) when it
    /// offers one: a Hartree–Fock prelude and a cheaper evaluation of the term
    /// before the term itself. The converged state is the term's own; only the
    /// path to it changes, and with it the last bits of the result.
    ///
    /// Read by the RHF driver only. On a degenerate open shell the path can
    /// choose which of several equivalent UHF solutions is reached, which
    /// broke the smoothness of energies across nearby geometries.
    pub warmup: bool,
    /// The starting density is a converged solution carried from a nearby
    /// state (a displaced geometry seeded from its reference): a term's
    /// warm-up then starts at its corrected stage, the cheaper evaluation
    /// plus a defect correction taken at the starting density, without the
    /// prelude and the uncorrected stage that exist to get near a solution.
    /// Changes the path alone, like [`Self::warmup`]; ignored without it.
    pub carried_start: bool,
}

/// Which two-electron representation the Fock builds contract.
///
/// The dense array is exact and costs `n⁴` memory and `n⁴` work per build;
/// past a hundred or so functions it is the whole calculation. The fitted
/// tensor is `naux · n²` on both counts, with `naux ≈ 3–5 n`, at the price of a
/// fitting error the auxiliary basis was designed to keep small — measured at
/// the 1e-5 Ha scale for `def2-universal-JKFIT` on the molecules in
/// `tests/tests/density_fitting.rs`.
///
/// The direct path evaluates the same integrals as the dense one without
/// storing them: `O(n²)` memory and the kernel's work on every build. It is
/// what runs past the dense ceiling when the fitted Hamiltonian is not
/// wanted.
///
/// The default is dense: it is the representation every golden value was
/// recorded through, and the one whose error is zero. A caller opts in to
/// fitting or to the direct path by name, and the choice is hashed into the
/// job's identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FockBuild {
    /// The exact `n⁴` array, contracted by `qemicore_ints::two_electron`.
    #[default]
    Dense,
    /// Density fitting over the named auxiliary basis, contracted by
    /// `qemicore_ints::rij` from the tensor's triangular pair storage
    /// (`naux · n(n+1)/2` doubles held for the length of the SCF).
    ///
    /// The name is the basis library's display name — a static string, so the
    /// settings stay `Copy` — resolved through
    /// `qemicore_basis::library::canonical_name`.
    DensityFitted {
        /// Auxiliary basis for the fit, e.g. [`DEFAULT_AUXILIARY`].
        auxiliary: &'static str,
    },
    /// Integral-direct: no two-electron integral stored, every Fock build
    /// re-evaluates the screened shell quartets (`qemicore_ints::direct`).
    ///
    /// The exact Hamiltonian at `O(n²)` memory — the path past the dense
    /// array's ceiling — paying the kernel once per build instead of once per
    /// calculation. Native backend only: the trait exposes no per-quartet
    /// evaluation, so the direct path reads the McMurchie–Davidson kernel
    /// itself.
    Direct,
}

/// The auxiliary basis a density-fitted Fock build uses unless told otherwise.
///
/// Weigend's universal Coulomb-and-exchange fitting set: one auxiliary basis
/// designed to serve orbital bases from double to quadruple zeta (F. Weigend,
/// *J. Comput. Chem.* **29**, 167 (2008)).
pub const DEFAULT_AUXILIARY: &str = "def2-universal-JKFIT";

/// Fitting error to budget per atom, in Hartree, for a Coulomb-and-exchange
/// fitting set on a Hartree–Fock energy.
///
/// A heuristic, and labelled as one on the error term. Weigend's universal set
/// was designed for errors in total Hartree–Fock energies of a few tens of
/// micro-Hartree per atom; the value here covers the fitted-versus-dense
/// differences measured in `tests/tests/density_fitting.rs` with margin. It
/// is not a bound: an auxiliary set that does not fit a molecule's products
/// well can exceed it, which is what the confidence basis says.
pub const FITTING_ERROR_PER_ATOM: f64 = 1e-4;

/// What a density-fitted preparation produced, for the result and the budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittingInfo {
    /// Auxiliary basis the tensor was fitted over.
    pub auxiliary: &'static str,
    /// Auxiliary functions retained after the metric's near-null directions
    /// were dropped.
    pub naux: usize,
    /// Auxiliary functions the basis offered.
    pub naux_offered: usize,
    /// Storage ratio against the dense array.
    pub compression: f64,
    /// Fitting error budgeted for this molecule, in Hartree.
    pub error_estimate: f64,
}

impl FittingInfo {
    /// The error-budget term the fit contributes.
    ///
    /// A `Factorization` term, like a Cholesky rank truncation: both replace
    /// the exact two-electron Hamiltonian with a low-rank one. Unlike the
    /// Cholesky term this one is heuristic rather than a bound, and says so.
    #[must_use]
    pub fn error_term(&self) -> ErrorTerm {
        ErrorTerm {
            kind: TermKind::Factorization,
            minus: self.error_estimate,
            plus: self.error_estimate,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(format!(
                "density fitting over {} ({} of {} auxiliary functions); \
                 {FITTING_ERROR_PER_ATOM:.0e} Ha per atom, after Weigend 2008",
                self.auxiliary, self.naux, self.naux_offered
            )),
        }
    }
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: 1e-8,
            max_iterations: 60,
            linear_dependency_threshold: 1e-7,
            diis_space: 8,
            electric_field: [0.0; 3],
            guess: InitialGuess::default(),
            level_shift: 0.0,
            second_order: SecondOrderSettings::default(),
            soft_modes: SoftModeSettings::default(),
            stability: StabilitySettings::default(),
            keep_integrals: false,
            keep_fit: false,
            fock: FockBuild::Dense,
            warmup: true,
            carried_start: false,
        }
    }
}

/// Everything computed once, before the first iteration.
#[derive(Debug)]
pub struct Prepared {
    /// Overlap matrix.
    pub overlap: Matrix<f64>,
    /// Core Hamiltonian, `T + V`.
    pub h_core: Matrix<f64>,
    /// Canonical orthogonalizer `X = U d^{-1/2}`, possibly rank-reduced.
    ///
    /// Canonical rather than Löwdin's symmetric `U d^{-1/2} Uᵀ`; the difference
    /// matters as soon as linear dependencies are dropped, because only the
    /// canonical form can be rectangular. See [`linalg::sqrt_inv_sym`].
    pub x: Matrix<f64>,
    /// Two-electron integrals, dense or fitted per [`ScfSettings::fock`].
    pub eri: Repulsion,
    /// What the fit produced, when the integrals are fitted.
    pub fitting: Option<FittingInfo>,
    /// The inverse root of the fitting metric the fitted tensor absorbed,
    /// when the caller asked to keep the fit ([`ScfSettings::keep_fit`]).
    pub fit_root: Option<Matrix<f64>>,
    /// Nuclear repulsion energy.
    pub e_nuclear: f64,
    /// Basis function count.
    pub nbf: usize,
}

/// Borrowed numerical inputs shared by molecular and finite-basis iterations.
/// Ownership, preparation, provider identity and exports stay with the caller.
#[derive(Clone, Copy)]
pub(crate) struct Operators<'a> {
    pub overlap: &'a Matrix<f64>,
    pub h_core: &'a Matrix<f64>,
    pub x: &'a Matrix<f64>,
    pub eri: &'a dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    pub fitting: Option<FittingInfo>,
    pub e_nuclear: f64,
    pub nbf: usize,
}

impl Prepared {
    pub(crate) fn operators(&self) -> Operators<'_> {
        Operators {
            overlap: &self.overlap,
            h_core: &self.h_core,
            x: &self.x,
            eri: &self.eri,
            fitting: self.fitting,
            e_nuclear: self.e_nuclear,
            nbf: self.nbf,
        }
    }
}

/// `−F·μ_nuc`, the energy of the nuclei in a uniform field.
fn nuclear_field_energy(mol: &Molecule, field: [f64; 3]) -> f64 {
    let mut energy = 0.0;
    for atom in &mol.atoms {
        let z = f64::from(atom.z);
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            energy -= field[k] * z * r[k];
        }
    }
    energy
}

/// Compute integrals and the orthogonalizer.
///
/// `min_orbitals` is the largest occupied count any spin will need; linear
/// dependencies can shrink the orbital space below it, which is a hard failure
/// rather than something to discover mid-iteration.
///
/// # Errors
/// Propagates integral failures, and returns [`QError::Numeric`] if linear
/// dependencies leave too few orbitals to hold the electrons.
pub fn prepare(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    min_orbitals: usize,
) -> Result<Prepared> {
    prepare_impl(
        ctx,
        mol,
        basis,
        engine,
        settings,
        min_orbitals,
        Core::Ordinary(None),
        Screening::default(),
    )
}

/// Native preparation for a validated model Hamiltonian; never infer valence
/// occupation or ion repulsion from physical nuclear charges in this path.
pub(crate) fn prepare_model(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    model: &qemicore_ints::relativistic::ecp::LocalTerms,
) -> Result<Prepared> {
    prepare_impl(
        ctx,
        mol,
        basis,
        &qemicore_ints::MdEngine,
        settings,
        model.occupation.alpha,
        Core::Ordinary(Some(model)),
        Screening::default(),
    )
}

/// Native response preparation uses the same unscreened integral convention as
/// the explicit derivative kernels; ordinary energy/gradient defaults stay fixed.
pub(crate) fn prepare_model_unscreened(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    model: &qemicore_ints::relativistic::ecp::LocalTerms,
) -> Result<Prepared> {
    prepare_impl(
        ctx,
        mol,
        basis,
        &qemicore_ints::MdEngine,
        settings,
        model.occupation.alpha,
        Core::Ordinary(Some(model)),
        Screening { threshold: 0. },
    )
}

#[derive(Clone, Copy)]
enum Core<'a> {
    Ordinary(Option<&'a qemicore_ints::relativistic::ecp::LocalTerms>),
    X2c(&'a qemicore_ints::relativistic::x2c::MolecularHamiltonian<'a>),
}

/// Internal only: the caller retains the validated Hamiltonian and admits SCF
/// workspace for this exact molecule/basis. No ordinary field operator is valid.
pub(crate) fn prepare_x2c(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    n_occupied: usize,
    hamiltonian: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
) -> Result<Prepared> {
    prepare_x2c_screened(
        ctx,
        mol,
        basis,
        settings,
        n_occupied,
        hamiltonian,
        Screening::default(),
    )
}

/// Explicit screening for native response references; ordinary callers retain defaults.
pub(crate) fn prepare_x2c_screened(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: ScfSettings,
    n_occupied: usize,
    hamiltonian: &qemicore_ints::relativistic::x2c::MolecularHamiltonian<'_>,
    screening: Screening,
) -> Result<Prepared> {
    prepare_impl(
        ctx,
        mol,
        basis,
        &qemicore_ints::MdEngine,
        settings,
        n_occupied,
        Core::X2c(hamiltonian),
        screening,
    )
}

// Preserve the common integral/field/preparation order for every SCF flavour.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn prepare_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    min_orbitals: usize,
    core: Core<'_>,
    screening: Screening,
) -> Result<Prepared> {
    let model = match core {
        Core::Ordinary(model) => model,
        Core::X2c(_) => None,
    };
    if matches!(core, Core::X2c(_)) && settings.electric_field.iter().any(|&f| f != 0.0) {
        return Err(QError::InvalidInput {
            field: "scf.x2c.electric_field".into(),
            message: "X2C fields require picture-changed operators".into(),
        });
    }
    if model.is_some() && settings.electric_field.iter().any(|&f| f != 0.0) {
        return Err(QError::InvalidInput {
            field: "scf.model.electric_field".into(),
            message: "model RHF does not support external fields".into(),
        });
    }
    // Shared value-order operators preserve the original integral matrix
    // construction. Two-electron preparation below remains Gaussian-specific.
    let basis_view = qemicore_basis::view::GaussianBasis::new(ctx, basis)?;
    let one_electron = |operator| {
        qemicore_ints::operator::MolecularOperator::new(basis_view, mol, engine, operator)
            .matrix(ctx)
    };
    let (overlap, mut h_core) = if let Core::X2c(hamiltonian) = &core {
        (hamiltonian.overlap.clone(), hamiltonian.hcore.clone())
    } else {
        let overlap = one_electron(OneElectronOperator::Overlap)?;
        let kinetic = one_electron(OneElectronOperator::Kinetic)?;
        let nuclear = if let Some(model) = model {
            model.attraction.clone()
        } else {
            one_electron(OneElectronOperator::NuclearAttraction)?
        };
        (overlap, kinetic.axpy(1.0, &nuclear)?)
    };
    // A uniform field, when one is applied. `⟨μ|r_k|ν⟩` is the same integral the
    // dipole uses, so this costs three one-electron matrices and no new kernel.
    if settings.electric_field.iter().any(|f| *f != 0.0) {
        for (k, axis) in qemicore_ints::Axis::ALL.into_iter().enumerate() {
            let strength = settings.electric_field[k];
            if strength == 0.0 {
                continue;
            }
            let moment = one_electron(OneElectronOperator::Dipole(axis))?;
            h_core = h_core.axpy(strength, &moment)?;
        }
    }
    // Bracketed by a stage because it is the longest silent stretch in the
    // engine: on a large molecule the ERI build outlasts every other phase
    // combined and emits nothing, so a caller watching the stream sees the run
    // stop responding. `tests/tests/cancellation.rs` had to `sleep` rather than
    // poll for exactly this reason, and says so.
    //
    // A stage rather than a progress event: the build is one call with no
    // reportable interior, so what a caller needs is a start and an end, which
    // is the same shape a tracing span wants.
    let (eri, fitting, fit_root) = {
        let stage = ctx.stage("integrals");
        match settings.fock {
            // The exact integrals in the engine's packed storage when it has
            // one: an eighth of the array, and of the memory traffic of every
            // Fock build. Storage, not a different calculation — the engine
            // promises the packed values unpack to its dense array bitwise,
            // and `FockBuild` (part of the job's identity) does not change.
            // An engine without a packed path keeps the dense array.
            FockBuild::Dense => (
                match engine.eri_packed(stage.ctx(), basis, screening, Derivative::Value)? {
                    Some(packed) => Repulsion::Packed(packed),
                    None => Repulsion::Dense(engine.eri_dense(
                        stage.ctx(),
                        basis,
                        screening,
                        Derivative::Value,
                    )?),
                },
                None,
                None,
            ),
            FockBuild::Direct => (
                // The engine's own handle: `Direct::new` for every engine
                // that does not choose a four-centre kernel.
                Repulsion::Direct(engine.direct(stage.ctx(), basis, screening)?),
                None,
                None,
            ),
            // The fitted tensor in triangular pair storage: half the square
            // tensor, never held beside it, and contracted to the square
            // builders' matrices bit for bit (`qemicore_ints::rij`). Storage,
            // not a different calculation; the record below reports the
            // fit's rank compression, which does not depend on the storage.
            FockBuild::DensityFitted { auxiliary } => {
                // A vendored set by its name, or the set generated from the
                // orbital basis for one of the automatic spellings.
                let aux =
                    qemicore_ints::autoaux::fitting_basis(stage.ctx(), mol, basis, auxiliary)?;
                // The same tensor either way; the inverse root is kept beside
                // it only for a caller that will differentiate the fit.
                let df::FitFactors { fitted, root } =
                    df::fit_packed_with_root(stage.ctx(), basis, &aux)?;
                let info = FittingInfo {
                    auxiliary,
                    naux: fitted.naux,
                    naux_offered: fitted.naux_offered,
                    compression: fitted.compression(),
                    error_estimate: FITTING_ERROR_PER_ATOM * mol.atoms.len() as f64,
                };
                (
                    Repulsion::FittedPacked(fitted),
                    Some(info),
                    settings.keep_fit.then_some(root),
                )
            }
        }
    };
    // The nuclei sit in the field too. Without this the SCF energy under a field
    // would be missing `−F·μ_nuc` — a term that is constant at fixed geometry
    // and therefore invisible to the density, but not to `E(F)`, which is the
    // independent route a finite-field property is checked against.
    let e_nuclear = if let Core::X2c(hamiltonian) = core {
        match &hamiltonian.nuclear_model {
            qemicore_ints::relativistic::x2c::NuclearModel::Point => mol.nuclear_repulsion()?,
            qemicore_ints::relativistic::x2c::NuclearModel::Gaussian(nuclei) => {
                nuclei.repulsion(ctx, mol)?.as_hartree()
            }
        }
    } else if let Some(model) = model {
        model.nuclear_repulsion
    } else {
        mol.nuclear_repulsion()? + nuclear_field_energy(mol, settings.electric_field)
    };

    // Canonical orthogonalization. The threshold is a recorded parameter, not an
    // implementation detail: it can change the dimension of the orbital space.
    let x = linalg::sqrt_inv_sym(ctx, &overlap, settings.linear_dependency_threshold)?;
    if matches!(core, Core::X2c(_)) && x.cols() != overlap.rows() {
        return Err(QError::InvalidInput {
            field: "scf.x2c.linear_dependency_threshold".into(),
            message: "X2C requires the complete recontracted orbital space; pruning is unsupported"
                .into(),
        });
    }
    if x.cols() < min_orbitals {
        return Err(QError::Numeric {
            operation: "scf/orthogonalize".into(),
            message: format!(
                "linear dependencies left {} orbitals, too few for {min_orbitals} electrons \
                 of one spin",
                x.cols()
            ),
        });
    }

    Ok(Prepared {
        overlap,
        h_core,
        x,
        eri,
        fitting,
        fit_root,
        e_nuclear,
        nbf: basis.n_functions(),
    })
}

/// What [`prepare`] computes before its two-electron integrals: the
/// one-electron operators, the orthogonalizer and the constant energy.
///
/// A run on a caller-supplied interaction ([`crate::provider`]) needs exactly
/// this much of the native preparation, and none of the integral storage.
#[derive(Debug)]
pub(crate) struct CoreOperators {
    pub overlap: Matrix<f64>,
    pub h_core: Matrix<f64>,
    pub x: Matrix<f64>,
    pub e_nuclear: f64,
    pub nbf: usize,
}

impl CoreOperators {
    /// The iteration's borrowed view, with `eri` as the two-electron part.
    pub(crate) fn operators<'a>(
        &'a self,
        eri: &'a dyn qemicore_tensor::mean_field::TwoElectron<Value = f64>,
    ) -> Operators<'a> {
        Operators {
            overlap: &self.overlap,
            h_core: &self.h_core,
            x: &self.x,
            eri,
            fitting: None,
            e_nuclear: self.e_nuclear,
            nbf: self.nbf,
        }
    }
}

/// The ordinary all-electron branch of [`prepare`] without its integral
/// stage: the same operators built by the same calls in the same order, so a
/// supplied interaction that contracts the native integrals reproduces the
/// native run to the bit (asserted in `tests/provider_equivalence.rs`, field
/// included). The two must be changed together.
pub(crate) fn prepare_core_operators(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    min_orbitals: usize,
) -> Result<CoreOperators> {
    let basis_view = qemicore_basis::view::GaussianBasis::new(ctx, basis)?;
    let one_electron = |operator| {
        qemicore_ints::operator::MolecularOperator::new(basis_view, mol, engine, operator)
            .matrix(ctx)
    };
    let overlap = one_electron(OneElectronOperator::Overlap)?;
    let kinetic = one_electron(OneElectronOperator::Kinetic)?;
    let nuclear = one_electron(OneElectronOperator::NuclearAttraction)?;
    let mut h_core = kinetic.axpy(1.0, &nuclear)?;
    if settings.electric_field.iter().any(|f| *f != 0.0) {
        for (k, axis) in qemicore_ints::Axis::ALL.into_iter().enumerate() {
            let strength = settings.electric_field[k];
            if strength == 0.0 {
                continue;
            }
            let moment = one_electron(OneElectronOperator::Dipole(axis))?;
            h_core = h_core.axpy(strength, &moment)?;
        }
    }
    let e_nuclear = mol.nuclear_repulsion()? + nuclear_field_energy(mol, settings.electric_field);
    let x = linalg::sqrt_inv_sym(ctx, &overlap, settings.linear_dependency_threshold)?;
    if x.cols() < min_orbitals {
        return Err(QError::Numeric {
            operation: "scf/orthogonalize".into(),
            message: format!(
                "linear dependencies left {} orbitals, too few for {min_orbitals} electrons \
                 of one spin",
                x.cols()
            ),
        });
    }
    Ok(CoreOperators {
        overlap,
        h_core,
        x,
        e_nuclear,
        nbf: basis.n_functions(),
    })
}

/// Diagonalize a Fock matrix in the orthonormal basis.
///
/// Returns orbital energies (ascending) and coefficients in the AO basis.
///
/// # Errors
/// Propagates matrix and eigensolver failures.
pub fn diagonalize(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    x: &Matrix<f64>,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    let f_ortho = x.transpose().matmul(fock)?.matmul(x)?;
    let (energies, c_ortho) = linalg::eigh(ctx, &f_ortho)?;
    Ok((energies, x.matmul(&c_ortho)?))
}

/// Diagonalize a Fock matrix with the virtual block raised by `shift`.
///
/// `density` is the single-spin density defining the occupied space. A zero
/// shift takes the same path as [`diagonalize`] with no extra arithmetic, so the
/// feature costs nothing when unused.
///
/// The returned *virtual* orbital energies carry the shift. Callers that report
/// orbital energies must diagonalize the unshifted matrix — the drivers do this
/// at convergence anyway, for an unrelated reason.
///
/// # Errors
/// Propagates matrix and eigensolver failures.
pub fn diagonalize_shifted(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    x: &Matrix<f64>,
    overlap: &Matrix<f64>,
    density: &Matrix<f64>,
    shift: f64,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    if shift == 0.0 {
        return diagonalize(ctx, fock, x);
    }
    let f_ortho = x.transpose().matmul(fock)?.matmul(x)?;
    let projector = levelshift::occupied_projector(x, overlap, density)?;
    let shifted = levelshift::apply(&f_ortho, &projector, shift)?;
    let (energies, c_ortho) = linalg::eigh(ctx, &shifted)?;
    Ok((energies, x.matmul(&c_ortho)?))
}

/// Density from the lowest `n_occ` orbitals: `P = scale · Σ_occ C Cᵀ`.
///
/// `scale` is 2 for a spin-summed closed-shell density and 1 for a single-spin
/// density. Occupying the lowest orbitals enforces the aufbau principle every
/// iteration; accumulation is in a fixed index order.
#[must_use]
pub fn density_from_coefficients(
    coefficients: &Matrix<f64>,
    n_occ: usize,
    nbf: usize,
    scale: f64,
) -> Matrix<f64> {
    let mut density = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for i in 0..n_occ {
                acc += coefficients.get(mu, i) * coefficients.get(nu, i);
            }
            density.set(mu, nu, scale * acc);
        }
    }
    density
}

/// The commutator `FPS − SPF`, whose norm measures SCF stationarity.
///
/// It vanishes exactly when the density commutes with the Fock matrix, which is
/// the converged condition — unlike an energy change, which can be small while
/// the orbitals are still moving.
///
/// # Errors
/// Propagates matrix multiplication failures.
pub fn commutator_error(
    fock: &Matrix<f64>,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let fps = fock.matmul(density)?.matmul(overlap)?;
    let spf = overlap.matmul(density)?.matmul(fock)?;
    fps.axpy(-1.0, &spf)
}

/// Reject a non-finite energy before it is reported as a result.
///
/// A diverging SCF produces `NaN`, and `NaN < threshold` is false, so the
/// iteration silently runs to the limit and reports `SCF_NO_CONV` — which reads
/// as "needed more cycles" when the truth is "the arithmetic broke". The
/// distinction matters because the remediations are opposite: raise the limit
/// versus fix the input or the guess.
///
/// # Errors
/// Returns [`QError::Numeric`] when the energy is not finite.
pub fn ensure_finite(energy: f64, stage: &str) -> Result<()> {
    if energy.is_finite() {
        return Ok(());
    }
    Err(QError::Numeric {
        operation: stage.to_string(),
        message: format!(
            "energy evaluated to {energy}; the calculation diverged rather than \
             converging slowly, so raising the iteration limit will not help"
        ),
    })
}

/// `Σ_μν A_μν B_μν`, accumulated in a fixed index order.
#[must_use]
pub fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for mu in 0..a.rows() {
        for nu in 0..a.cols() {
            acc += a.get(mu, nu) * b.get(mu, nu);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_scale_distinguishes_closed_and_open_shell() {
        let mut c = Matrix::zeros(2, 2);
        c.set(0, 0, 1.0);
        c.set(1, 1, 1.0);
        let closed = density_from_coefficients(&c, 1, 2, 2.0);
        let single = density_from_coefficients(&c, 1, 2, 1.0);
        assert!((closed.get(0, 0) - 2.0).abs() < 1e-15);
        assert!((single.get(0, 0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn commutator_vanishes_when_matrices_commute() {
        let identity = Matrix::identity(3);
        let mut fock = Matrix::zeros(3, 3);
        for i in 0..3 {
            fock.set(i, i, f64::from(u8::try_from(i).expect("small")) - 1.0);
        }
        // Diagonal F with identity S and diagonal P: everything commutes.
        let error = commutator_error(&fock, &identity, &identity).expect("commutator");
        assert!(error.max_abs() < 1e-15);
    }

    #[test]
    fn trace_product_is_symmetric_in_its_arguments() {
        let a = Matrix::from_col_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]).expect("a");
        let b = Matrix::from_col_major(2, 2, vec![5.0, 6.0, 7.0, 8.0]).expect("b");
        assert!((trace_product(&a, &b) - trace_product(&b, &a)).abs() < 1e-15);
    }
}
