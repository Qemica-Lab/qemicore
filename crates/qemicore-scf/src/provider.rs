//! Molecular SCF on a caller-supplied two-electron interaction.
//!
//! [`crate::rhf::run_with`] and its siblings prepare the native integrals
//! themselves: `ScfSettings::fock` picks dense, fitted or direct, and that is
//! every representation they can run on. The iteration underneath has never
//! needed more than the [`TwoElectron`] contract — the native handle reaches
//! it as a trait object too — so the entry points here do the molecular
//! preparation those drivers do (one-electron operators, orthogonalizer,
//! field, atomic guess, stability admission) and hand the *same* iteration a
//! provider the caller built: seminumerical exchange beside any Coulomb
//! build, a range-separated exchange, a direct build with a recorded
//! screening bound.
//!
//! # Why this is a path beside the native one and not through it
//!
//! Nothing the native entry points execute is rerouted. They still build a
//! `qemicore_ints::Repulsion` and iterate on it; this module adds a second
//! preparation that stops before the integral stage. The shared iteration is
//! entered with the provider where the native handle would be, so a provider
//! that *is* the native handle reproduces the native run bit for bit —
//! energy, orbitals, iteration count — which `tests/provider_equivalence.rs`
//! asserts for RHF, UHF, ROHF and a contributed run.
//!
//! # What a provider has to say about itself
//!
//! A trait object cannot be asked what it approximates, so the caller states
//! it in [`Capabilities`], and each statement gates something:
//!
//! * [`Exchange`] — who applies a hybrid's exact-exchange fraction. A
//!   [`Exchange::Bare`] provider returns the exchange of its interaction and
//!   the driver scales it by the contribution's
//!   [`FockContribution::exact_exchange`], as it scales the native one. A
//!   [`Exchange::Weighted`] provider returns the functional's exchange with
//!   its weights inside; the driver keeps it whole, and a contribution that
//!   asks for any fraction but one beside it is refused, because the weights
//!   would be applied twice.
//! * `response` — whether the provider's general and antisymmetric exchange
//!   and its Coulomb build are the same linear map its Fock builds apply, on
//!   any trial density. Newton steps and stability analysis take
//!   Hessian-vector products from exactly those contractions; without the
//!   statement both are refused by name rather than run on a Hessian that
//!   belongs to another energy. [`first_order`] is the explicit way to ask
//!   for DIIS alone, and the modes in force are recorded on the result.
//! * `native_kernel` — whether the interaction is the Coulomb operator over
//!   this basis, up to a screening the provider declares. Analytic
//!   gradients, Hessians and response properties differentiate the native
//!   integrals; they are the derivative of the energy that was minimised
//!   only under this statement. Results come back as
//!   [`crate::finite_basis`] states, which no molecular derivative consumer
//!   accepts, and [`Outcome::molecular`] hands out a molecular reference
//!   only when the statement was made.
//!
//! Density-difference builds follow the provider's own
//! [`TwoElectron::supports_density_differences`], as they do for the native
//! handle, and the answer is recorded.
//!
//! # Energy
//!
//! The iteration forms the energy from the Fock matrix it has just built:
//! every Coulomb and exchange matrix in it, at the first iteration and at
//! the converged one, is the provider's. The atomic-density guess converges
//! isolated atoms on the native integrals; that fixes where the iteration
//! starts and enters no reported number.
//!
//! # With a contribution present
//!
//! As on the native path: the Newton step uses the Hessian of the
//! two-electron part alone (a functional supplies no kernel here), with the
//! exact gradient and a trust region scored against the true energy, and the
//! stability analysis is not run, since its kernel is Hartree–Fock's.
//!
//! # Not accepted
//!
//! `ScfSettings::fock` other than the default and `keep_integrals`: both
//! describe the native integral storage, which this path does not build, and
//! a result that reported a fit or handed back an array would be describing
//! integrals the run never used.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_tensor::mean_field::TwoElectron;

use crate::driver::{FockBuild, ScfSettings, diagonalize, prepare_core_operators};
use crate::finite_basis::{RhfResult, RohfResult, UhfResult};
use crate::fock::FockContribution;
use crate::guess::{Guess, GuessInputs, seed};
use crate::soscf::SecondOrderMode;
use crate::stability::{self, StabilityMode};
use crate::{rhf, rohf, uhf};

pub mod rijcosx;
pub mod screened;

/// Who applies a hybrid functional's exact-exchange fraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exchange {
    /// The provider returns the exchange matrix of its interaction and
    /// nothing else; the driver multiplies it by the contribution's
    /// [`FockContribution::exact_exchange`] (one for Hartree–Fock).
    Bare,
    /// The provider's exchange already carries the functional's weights
    /// (a range-separated `c_SR K + (c_LR − c_SR) K^LR`, say). The driver
    /// keeps it whole and refuses a contribution whose fraction is not one.
    Weighted,
}

/// What the caller states about a provider. See the module documentation
/// for what each statement gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Who scales the exchange.
    pub exchange: Exchange,
    /// The Coulomb, general-exchange and antisymmetric-exchange contractions
    /// are the linear map of the Fock builds, on any trial density: Newton
    /// steps and stability analysis may use them.
    pub response: bool,
    /// The interaction is the Coulomb operator over the run's basis, up to
    /// the provider's declared screening: consumers that differentiate the
    /// native integrals describe this energy.
    pub native_kernel: bool,
}

/// A two-electron interaction with what the caller states about it.
#[derive(Clone, Copy)]
pub struct Interaction<'a> {
    /// The contractions, over the run's ordered basis.
    pub provider: &'a dyn TwoElectron<Value = f64>,
    /// What ran, for the result: the approximation and every setting that
    /// changes its numbers. A job layer hashes this string, so two
    /// interactions that can give different energies need different ones.
    pub identity: &'a str,
    /// The caller's statements.
    pub capabilities: Capabilities,
    /// The largest transient storage one contraction of the provider needs,
    /// checked against the memory budget before anything is built. The
    /// provider's own admission still runs on every call.
    pub workspace_bytes: u64,
}

impl std::fmt::Debug for Interaction<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Interaction")
            .field("identity", &self.identity)
            .field("capabilities", &self.capabilities)
            .field("workspace_bytes", &self.workspace_bytes)
            .finish_non_exhaustive()
    }
}

/// What a run on a supplied interaction records about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// [`Interaction::identity`], verbatim.
    pub identity: String,
    /// Who scaled the exchange.
    pub exchange: Exchange,
    /// The fraction the driver applied to the provider's exchange: the
    /// contribution's for [`Exchange::Bare`], one for [`Exchange::Weighted`].
    pub exact_exchange: f64,
    /// The contribution run beside the interaction, by its own name.
    pub contribution: Option<&'static str>,
    /// Whether the response statement was made.
    pub response: bool,
    /// Whether the native-kernel statement was made.
    pub native_kernel: bool,
    /// Whether Fock builds could be density-difference builds
    /// ([`TwoElectron::supports_density_differences`] at entry).
    pub density_differences: bool,
    /// The second-order mode the iteration ran under.
    pub second_order: SecondOrderMode,
    /// The stability mode the run was asked for. With a contribution present
    /// no analysis is run in any mode, and the state's report is `None`.
    pub stability: StabilityMode,
}

/// A consumer that differentiates the native integrals of a converged state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumer {
    /// Analytic nuclear gradients.
    Gradient,
    /// Analytic nuclear Hessians.
    Hessian,
    /// Coupled-perturbed response to a field: polarizabilities and what is
    /// built on them.
    Polarizability,
}

impl Consumer {
    fn label(self) -> &'static str {
        match self {
            Self::Gradient => "an analytic nuclear gradient",
            Self::Hessian => "an analytic nuclear Hessian",
            Self::Polarizability => "an analytic polarizability response",
        }
    }
}

impl Record {
    /// Whether `consumer` describes the energy this run minimised.
    ///
    /// # Errors
    /// [`QError::Unsupported`], naming the consumer and the interaction,
    /// unless the native-kernel statement was made.
    pub fn require(&self, consumer: Consumer) -> Result<()> {
        if self.native_kernel {
            return Ok(());
        }
        Err(QError::Unsupported {
            what: format!(
                "{} of an SCF that ran on the supplied interaction `{}`",
                consumer.label(),
                self.identity
            ),
            hint: Some(
                "the derivative integrals are those of the native Coulomb operator, and this \
                 interaction does not declare that it is that operator; differentiating them \
                 would describe a different energy. Use finite differences of the energy, or \
                 an interaction that declares a native kernel"
                    .into(),
            ),
        })
    }
}

/// A converged state with the record of the interaction it ran on.
///
/// `scf` is a [`crate::finite_basis`] state on purpose: no gradient,
/// Hessian or response routine takes one.
#[derive(Debug, Clone)]
pub struct Outcome<T> {
    /// The converged state. Its `energy_constant` is the nuclear repulsion,
    /// field term included.
    pub scf: T,
    /// The interaction the state was converged on.
    pub provider: Record,
}

impl Outcome<RhfResult> {
    /// The state as a molecular closed-shell reference, for `consumer`.
    ///
    /// # Errors
    /// As [`Record::require`].
    pub fn molecular(&self, consumer: Consumer) -> Result<rhf::RhfResult> {
        self.provider.require(consumer)?;
        let r = self.scf.clone();
        Ok(rhf::RhfResult {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_nuclear: r.energy_constant,
            orbital_energies: r.orbital_energies,
            coefficients: r.coefficients,
            density: r.density,
            iterations: r.iterations,
            residual: r.residual,
            n_occupied: r.n_occupied,
            budget: r.budget,
            stability: r.stability,
            eri: None,
            fitting: None,
            fit: None,
        })
    }
}

impl Outcome<UhfResult> {
    /// The state as a molecular unrestricted reference, for `consumer`.
    ///
    /// # Errors
    /// As [`Record::require`].
    pub fn molecular(&self, consumer: Consumer) -> Result<uhf::UhfResult> {
        self.provider.require(consumer)?;
        let r = self.scf.clone();
        Ok(uhf::UhfResult {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_nuclear: r.energy_constant,
            alpha: r.alpha,
            beta: r.beta,
            iterations: r.iterations,
            residual: r.residual,
            s_squared: r.s_squared,
            s_squared_exact: r.s_squared_exact,
            budget: r.budget,
            stability: r.stability,
            fitting: None,
        })
    }
}

impl Outcome<RohfResult> {
    /// The state as a molecular restricted-open reference, for `consumer`.
    ///
    /// # Errors
    /// As [`Record::require`].
    pub fn molecular(&self, consumer: Consumer) -> Result<rohf::RohfResult> {
        self.provider.require(consumer)?;
        let r = self.scf.clone();
        Ok(rohf::RohfResult {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_nuclear: r.energy_constant,
            orbital_energies: r.orbital_energies,
            coefficients: r.coefficients,
            density_alpha: r.density_alpha,
            density_beta: r.density_beta,
            iterations: r.iterations,
            residual: r.residual,
            occupation: r.occupation,
            stability: r.stability,
            budget: r.budget,
            fitting: None,
        })
    }
}

/// `settings` with Newton steps and stability analysis off: what an
/// interaction without the response statement can run under. The modes are
/// recorded on the result, so the choice stays visible.
#[must_use]
pub fn first_order(mut settings: ScfSettings) -> ScfSettings {
    settings.second_order.mode = SecondOrderMode::Off;
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// The molecular controls that say what finite-basis `scf` says, starting
/// from the named `guess` instead of a supplied orbital frame.
///
/// For a driver that already takes [`crate::finite_basis::Settings`] and
/// gains a path through this module. `provider_workspace_bytes` is not a
/// control of the iteration; the caller adds it to
/// [`Interaction::workspace_bytes`].
#[must_use]
pub fn molecular_settings(
    scf: crate::finite_basis::Settings,
    guess: crate::guess::InitialGuess,
) -> ScfSettings {
    ScfSettings {
        convergence: scf.convergence,
        max_iterations: scf.max_iterations,
        linear_dependency_threshold: scf.linear_dependency_threshold,
        diis_space: scf.diis_space,
        level_shift: scf.level_shift.as_hartree(),
        second_order: scf.second_order,
        stability: scf.stability,
        guess,
        ..ScfSettings::default()
    }
}

fn unsupported(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.into()),
    }
}

/// Everything refused before a matrix is built, and the record of what was
/// accepted.
fn admit(
    ctx: &Ctx,
    settings: ScfSettings,
    interaction: &Interaction<'_>,
    contribution: Option<&dyn FockContribution>,
) -> Result<Record> {
    ctx.check_cancelled()?;
    let identity = interaction.identity;
    if identity.trim().is_empty() {
        return Err(QError::InvalidInput {
            field: "scf.provider.identity".into(),
            message: "a supplied interaction needs an identity to be recorded under".into(),
        });
    }
    if settings.fock != FockBuild::Dense {
        return Err(unsupported(
            format!(
                "the native Fock build {:?} beside the supplied interaction `{identity}`",
                settings.fock
            ),
            "a supplied interaction replaces the native integrals: no density fit is \
             performed and none can be reported. Leave `fock` at its default, or run the \
             native driver",
        ));
    }
    if settings.keep_integrals {
        return Err(unsupported(
            format!("keeping the dense integrals of the supplied interaction `{identity}`"),
            "this path stores no four-index array; a consumer that needs one builds it, and \
             answers for whether it is the interaction this state was converged on",
        ));
    }
    let capabilities = interaction.capabilities;
    if !capabilities.response {
        if settings.second_order.mode != SecondOrderMode::Off {
            return Err(unsupported(
                format!("second-order SCF steps on the supplied interaction `{identity}`"),
                "the interaction does not declare that its response contractions are those of \
                 its Fock builds, so a Newton step would use the Hessian of another energy. \
                 Set `second_order.mode` to Off (`provider::first_order`) to run DIIS alone",
            ));
        }
        if settings.stability.mode != StabilityMode::Off {
            return Err(unsupported(
                format!("stability analysis on the supplied interaction `{identity}`"),
                "the interaction does not declare that its response contractions are those of \
                 its Fock builds, so the analysis would test another energy. Set \
                 `stability.mode` to Off (`provider::first_order`)",
            ));
        }
    }
    let requested = contribution.map_or(1.0, FockContribution::exact_exchange);
    if !(requested.is_finite() && (0.0..=1.0).contains(&requested)) {
        return Err(QError::InvalidInput {
            field: "scf.provider.exchange".into(),
            message: format!("an exact-exchange fraction must be in [0, 1]; got {requested}"),
        });
    }
    #[allow(clippy::float_cmp)]
    if capabilities.exchange == Exchange::Weighted && requested != 1.0 {
        return Err(QError::InvalidInput {
            field: "scf.provider.exchange".into(),
            message: format!(
                "the interaction `{identity}` returns an exchange that already carries its \
                 functional's weights, and the contribution `{}` asks the driver to scale \
                 exchange by {requested}: the weights would be applied twice. A contribution \
                 beside a weighted interaction must report an exact-exchange fraction of one",
                contribution.map_or("none", FockContribution::name)
            ),
        });
    }
    ctx.memory().check(interaction.workspace_bytes)?;
    Ok(Record {
        identity: identity.to_owned(),
        exchange: capabilities.exchange,
        exact_exchange: requested,
        contribution: contribution.map(FockContribution::name),
        response: capabilities.response,
        native_kernel: capabilities.native_kernel,
        density_differences: interaction.provider.supports_density_differences(),
        second_order: settings.second_order.mode,
        stability: settings.stability.mode,
    })
}

/// What the convergence residue does not cover on this path.
fn omitted(record: &Record) -> Option<String> {
    (!record.native_kernel).then(|| {
        format!(
            "approximation and screening error of the supplied two-electron interaction `{}`",
            record.identity
        )
    })
}

/// Closed-shell SCF on a supplied interaction, with an optional contribution.
///
/// The molecular preparation, guess, DIIS, level shift, Newton rescue and
/// stability analysis are [`crate::rhf::run_with`]'s; only the two-electron
/// contractions are the provider's. `engine` supplies the one-electron
/// integrals and the atomic guess.
///
/// # Errors
/// Refuses, before any integral is built: an empty identity, a non-default
/// `fock` or `keep_integrals`, Newton or stability modes on an interaction
/// without the response statement, an exact-exchange fraction outside
/// `[0, 1]`, a fraction other than one beside an [`Exchange::Weighted`]
/// interaction, and a declared workspace over the memory budget. Then as
/// [`crate::rhf::run_with`], with the provider's own refusals, memory
/// admission and cancellation propagated from every contraction.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    interaction: Interaction<'_>,
    contribution: Option<&dyn FockContribution>,
) -> Result<Outcome<RhfResult>> {
    let ctx = ctx.child("scf");
    let record = admit(&ctx, settings, &interaction, contribution)?;
    let n_occ = mol.n_occupied_closed_shell()?;
    let core = prepare_core_operators(&ctx, mol, basis, engine, settings, n_occ)?;
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            core.nbf,
            core.x.cols(),
            stability::Determinant::Restricted { occupied: n_occ },
            settings.stability.classes,
        )?;
    }
    let occ = mol.occupation()?;
    let Guess {
        alpha: p_alpha,
        beta: p_beta,
    } = seed(
        &ctx,
        settings.guess,
        &GuessInputs {
            mol,
            basis,
            engine,
            h_core: &core.h_core,
            overlap: &core.overlap,
            x: &core.x,
            occ,
        },
    )?;
    let density = p_alpha.axpy(1.0, &p_beta)?;
    let mut result = rhf::iterate_operators(
        &ctx,
        core.operators(interaction.provider),
        density,
        n_occ,
        settings,
        contribution,
    )?;
    result.budget.omitted.extend(omitted(&record));
    Ok(Outcome {
        scf: RhfResult::from_native(result),
        provider: record,
    })
}

/// Unrestricted SCF on a supplied interaction, with an optional contribution.
/// See [`run_rhf`]; the iteration is [`crate::uhf::run_with`]'s.
///
/// # Errors
/// As [`run_rhf`] and [`crate::uhf::run_with`].
pub fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    interaction: Interaction<'_>,
    contribution: Option<&dyn FockContribution>,
) -> Result<Outcome<UhfResult>> {
    let ctx = ctx.child("uhf");
    let record = admit(&ctx, settings, &interaction, contribution)?;
    let occ = mol.occupation()?;
    let core = prepare_core_operators(&ctx, mol, basis, engine, settings, occ.alpha)?;
    if contribution.is_none() && settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            core.nbf,
            core.x.cols(),
            stability::Determinant::Unrestricted {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    let Guess {
        alpha: p_alpha,
        beta: p_beta,
    } = seed(
        &ctx,
        settings.guess,
        &GuessInputs {
            mol,
            basis,
            engine,
            h_core: &core.h_core,
            overlap: &core.overlap,
            x: &core.x,
            occ,
        },
    )?;
    let mut result = uhf::iterate_operators(
        &ctx,
        core.operators(interaction.provider),
        [p_alpha, p_beta],
        occ,
        settings,
        contribution,
        uhf::DiisMode::Independent,
    )?;
    result.budget.omitted.extend(omitted(&record));
    Ok(Outcome {
        scf: UhfResult::from_native(result),
        provider: record,
    })
}

/// Restricted open-shell Hartree–Fock on a supplied interaction.
/// See [`run_rhf`]; the iteration is [`crate::rohf::run_with`]'s, which takes
/// no contribution.
///
/// # Errors
/// As [`run_rhf`] and [`crate::rohf::run_with`].
pub fn run_rohf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    interaction: Interaction<'_>,
    convention: rohf::Convention,
) -> Result<Outcome<RohfResult>> {
    let ctx = ctx.child("rohf");
    let record = admit(&ctx, settings, &interaction, None)?;
    let occ = mol.occupation()?;
    let core = prepare_core_operators(&ctx, mol, basis, engine, settings, occ.alpha)?;
    if settings.stability.mode != StabilityMode::Off {
        stability::admit_analysis(
            &ctx,
            core.nbf,
            core.x.cols(),
            stability::Determinant::RestrictedOpen {
                alpha: occ.alpha,
                beta: occ.beta,
            },
            settings.stability.classes,
        )?;
    }
    let Guess {
        alpha: p_alpha,
        beta: p_beta,
    } = seed(
        &ctx,
        settings.guess,
        &GuessInputs {
            mol,
            basis,
            engine,
            h_core: &core.h_core,
            overlap: &core.overlap,
            x: &core.x,
            occ,
        },
    )?;
    let (_, coefficients) = diagonalize(&ctx, &core.h_core, &core.x)?;
    let mut result = rohf::iterate_operators(
        &ctx,
        core.operators(interaction.provider),
        [p_alpha, p_beta],
        coefficients,
        occ,
        settings,
        convention,
    )?;
    result.budget.omitted.extend(omitted(&record));
    Ok(Outcome {
        scf: RohfResult::from_native(result),
        provider: record,
    })
}
