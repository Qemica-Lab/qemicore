//! Kohn–Sham single points for range-separated hybrid functionals, with
//! nonlocal correlation where the functional has it.
//!
//! A functional such as ωB97M-V is four things at once: a semilocal
//! exchange-correlation energy on a grid, exact exchange over the short-range
//! Coulomb operator with one weight, exact exchange over the long-range
//! operator with another, and a nonlocal correlation energy. The SCF driver
//! knows one of the shapes — a grid term beside an exchange matrix scaled by
//! one number — so this module assembles the others around it without
//! touching it:
//!
//! * the two-electron interaction handed to the driver is
//!   [`qemicore_ints::range_separated::Hybrid`], whose exchange matrix is
//!   already `c_SR K^{SR} + c_LR K^{LR}`;
//! * the contribution handed to the driver is the semilocal quadrature plus
//!   the VV10 energy and potential ([`crate::nonlocal`]), and tells the driver
//!   to keep the provider's exchange whole.
//!
//! Those two statements only make sense together, which is why the
//! contribution type is private to this module: handed to any other driver
//! it would claim full Hartree–Fock exchange.
//!
//! # The energy
//!
//! ```text
//! E = Tr[P h] + ½ Tr[P J] − ½ Σ_σ Tr[P^σ K_eff[P^σ]] + E_xc^sl[ρ, ∇ρ, τ] + E_c^nl[ρ] + E_nn
//! K_eff = c_SR K + (c_LR − c_SR) K^{LR}
//! ```
//!
//! and the Kohn–Sham matrix of each spin is its derivative,
//! `F^σ = h + J − K_eff[P^σ] + V_xc^σ + V_nl`. [`Prepared::evaluate`] forms
//! both from scratch, independently of the SCF driver, so that the tests can
//! difference the one against the other and compare the driver's converged
//! energy with it.
//!
//! # What is here and what is refused
//!
//! Restricted and unrestricted single points, with dense or integral-direct
//! two-electron integrals. Not here, and refused where they would otherwise
//! be reached: analytic nuclear gradients (the attenuated integrals and VV10
//! have none here), every response property (the functional has no kernel),
//! density-fitted or seminumerical exchange, effective core potentials,
//! Newton and stability steps in the SCF (the driver has no response kernel
//! for a supplied contribution).
//!
//! That last refusal is the finite-basis driver's, which [`run`] goes
//! through. [`run_molecular`] hands the same provider and the same term to
//! the molecular drivers instead: a named starting guess, and Newton steps
//! on the Hessian of the two-electron part with the exact gradient. No
//! stability analysis is run on either path.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_ints::range_separated::{self as attenuated, Attenuation, Hybrid};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::Molecule;
use qemicore_scf::driver::trace_product;
use qemicore_scf::finite_basis::{self, Hamiltonian, RhfResult, UhfResult, contributed};
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::provider::{self, Capabilities, Exchange, Interaction, Record};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;

use crate::functional::{Functional, NonlocalCorrelation, RangeSeparation};
use crate::grid::{GridSettings, MolecularGrid};
use crate::nonlocal::{Parameters, Vv10};
use crate::nonlocal_xc::{Assembled, assemble};
use crate::xc::{
    XcIntegrator, quadrature_workspace_bytes_with_kinetic, scf_workspace_bytes_with_kinetic,
};

/// The grid the nonlocal correlation is integrated on when the caller has no
/// reason to choose another: 75 radial shells and angular degree 29 (a
/// 302-point sphere), the "(75, 302)" grid both the VV10 and the ωB97M-V
/// paper use for the nonlocal term.
pub const NONLOCAL_GRID: GridSettings = GridSettings {
    radial: 75,
    angular_degree: 29,
    prune: true,
};

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("dft.range_separated.{field}"),
        message: message.into(),
    }
}

/// Which determinant the SCF solves for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// Closed shell, one set of orbitals.
    Restricted,
    /// Separate alpha and beta orbitals.
    Unrestricted,
}

/// How the two-electron integrals are held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrals {
    /// Two dense `n⁴` arrays: the Coulomb operator's and the long-range
    /// operator's. `16 n⁴` bytes together, checked against the memory budget.
    Dense,
    /// Nothing stored: both operators re-evaluated per Fock build.
    Direct,
}

/// A range-separated-hybrid single point.
#[derive(Clone, Copy)]
pub struct Job<'a> {
    /// The molecule; its charge and multiplicity fix the occupations.
    pub mol: &'a Molecule,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The grid of the semilocal part. Refused below the functional's floor.
    pub grid: GridSettings,
    /// The grid of the nonlocal correlation; ignored by a functional without
    /// one. [`NONLOCAL_GRID`] is the literature's choice.
    pub nonlocal_grid: GridSettings,
    /// Dense or integral-direct two-electron integrals.
    pub integrals: Integrals,
    /// Schwarz screening of both operators.
    pub screening: Screening,
    /// Restricted or unrestricted.
    pub reference: Reference,
    /// SCF controls. Newton and stability modes must be off
    /// ([`contributed::Settings::default`] has them off).
    pub scf: finite_basis::Settings,
    /// Starting orbital frames, alpha then beta; a restricted solve reads the
    /// first. `None` starts from the core Hamiltonian.
    pub guess: Option<[&'a Matrix<f64>; 2]>,
}

/// The semilocal quadrature and the nonlocal correlation as one term for the
/// SCF driver, beside a [`Hybrid`] provider that already carries the
/// exchange weights.
struct Term {
    semilocal: XcIntegrator,
    nonlocal: Option<Vv10>,
}

impl Term {
    /// Both parts at `density`: the assembly shared with the functionals
    /// that have nonlocal correlation and no range separation
    /// ([`crate::nonlocal_xc`]).
    fn value(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Assembled> {
        assemble(ctx, &self.semilocal, self.nonlocal.as_ref(), density)
    }
}

impl FockContribution for Term {
    fn name(&self) -> &'static str {
        self.semilocal.name()
    }

    /// One: the provider beside this term returns the exchange with the
    /// functional's weights already applied.
    fn exact_exchange(&self) -> f64 {
        1.0
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        let value = self.value(ctx, density)?;
        Ok(Evaluated {
            energy: value.semilocal + value.nonlocal,
            fock: Some(value.fock),
        })
    }
}

/// The energy and the Kohn–Sham matrices of one density, from scratch.
#[derive(Debug, Clone)]
pub struct Evaluation {
    /// Total energy, in Hartree, nuclear repulsion included.
    pub energy_total: f64,
    /// `Tr[P h]`.
    pub one_electron: f64,
    /// `½ Tr[P J]`.
    pub coulomb: f64,
    /// `−½ Σ_σ Tr[P^σ K_eff[P^σ]]`: the exact exchange with both weights.
    pub exact_exchange: f64,
    /// The semilocal exchange-correlation energy.
    pub semilocal: f64,
    /// The nonlocal correlation energy; zero for a functional without one.
    pub nonlocal: f64,
    /// The Kohn–Sham matrix of each spin: one matrix for a restricted
    /// density, two for an unrestricted one.
    pub fock: Contribution,
}

/// The converged state.
#[derive(Debug, Clone)]
pub enum Converged {
    /// A restricted solution.
    Restricted(RhfResult),
    /// An unrestricted solution.
    Unrestricted(UhfResult),
}

impl Converged {
    /// Total energy, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        match self {
            Self::Restricted(r) => r.energy_total,
            Self::Unrestricted(r) => r.energy_total,
        }
    }

    /// The converged density.
    #[must_use]
    pub fn density(&self) -> Density<'_> {
        match self {
            Self::Restricted(r) => Density::Restricted(&r.density),
            Self::Unrestricted(r) => Density::Unrestricted {
                alpha: &r.alpha.density,
                beta: &r.beta.density,
            },
        }
    }

    fn budget(&self) -> &Budget {
        match self {
            Self::Restricted(r) => &r.budget,
            Self::Unrestricted(r) => &r.budget,
        }
    }
}

/// What a range-separated-hybrid single point returns.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// Total energy, in Hartree: the SCF driver's.
    pub energy_total: f64,
    /// The converged state from the shared SCF driver.
    pub state: Converged,
    /// The energy and its parts re-evaluated from scratch at the converged
    /// density, independently of the driver's own assembly.
    pub evaluation: Evaluation,
    /// The functional's name.
    pub functional: &'static str,
    /// The exact-exchange split the run used.
    pub range_separation: RangeSeparation,
    /// The nonlocal correlation the run used, if any.
    pub nonlocal_correlation: Option<NonlocalCorrelation>,
    /// Grid points of the semilocal quadrature.
    pub points: usize,
    /// Grid points of the nonlocal double sum; zero without one.
    pub nonlocal_points: usize,
    /// The SCF's budget, with what this module does not estimate named.
    pub budget: Budget,
}

/// The two integral representations, held for the length of a calculation.
struct Operators {
    coulomb: Repulsion,
    long_range: Repulsion,
}

/// Everything a range-separated-hybrid calculation holds between Fock
/// builds: the one-electron matrices, both two-electron operators, and the
/// grids.
pub struct Prepared<'a> {
    job: Job<'a>,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    operators: Operators,
    split: RangeSeparation,
    nonlocal: Option<NonlocalCorrelation>,
    term: Term,
    nuclear: f64,
}

impl std::fmt::Debug for Prepared<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prepared")
            .field("functional", &self.term.semilocal.name())
            .field("range_separation", &self.split)
            .field("nonlocal_correlation", &self.nonlocal)
            .field("points", &self.term.semilocal.points())
            .finish_non_exhaustive()
    }
}

impl<'a> Prepared<'a> {
    /// Build the integrals and the grids for `functional` on `job`.
    ///
    /// # Errors
    /// Refuses a functional that is not a range-separated hybrid (it runs
    /// through [`crate::contribution::XcContribution`]), a split outside
    /// `[0, 1]` or an `ω` that is not positive, a grid below the functional's
    /// floor, an open-shell molecule under [`Reference::Restricted`], dense
    /// integrals over the memory budget; propagates everything the integral
    /// engine, the grid builder and [`Vv10::new`] refuse, and cancellation.
    pub fn new(ctx: &Ctx, functional: Box<dyn Functional>, job: &Job<'a>) -> Result<Self> {
        ctx.check_cancelled()?;
        let name = functional.name();
        let Some(split) = functional.range_separation() else {
            return Err(QError::Unsupported {
                what: format!("the range-separated-hybrid driver for {name}"),
                hint: Some(
                    "this functional declares no range separation; run it as an ordinary \
                     exchange-correlation contribution"
                        .into(),
                ),
            });
        };
        let nonlocal = functional.nonlocal_correlation();
        let occupation = job.mol.occupation()?;
        if job.reference == Reference::Restricted && occupation.alpha != occupation.beta {
            return Err(invalid(
                "reference",
                format!(
                    "a restricted solve needs paired electrons; this molecule has {} alpha and \
                     {} beta",
                    occupation.alpha, occupation.beta
                ),
            ));
        }
        let attenuation = Attenuation::long_range(split.omega)?;

        let engine = MdEngine::new();
        let one =
            |operator| engine.one_electron(ctx, job.mol, job.basis, operator, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let core = one(OneElectronOperator::Kinetic)?
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;

        let operators = match job.integrals {
            Integrals::Dense => {
                // Two arrays live at once; each build checks only its own.
                let n = job.basis.n_functions() as u64;
                let both = n
                    .checked_pow(4)
                    .and_then(|n4| n4.checked_mul(16))
                    .ok_or_else(|| invalid("integrals", "the dense arrays overflow"))?;
                ctx.memory().check(both)?;
                Operators {
                    coulomb: Repulsion::Dense(engine.eri_dense(
                        ctx,
                        job.basis,
                        job.screening,
                        Derivative::Value,
                    )?),
                    long_range: Repulsion::Dense(attenuated::run(
                        ctx,
                        job.basis,
                        attenuation,
                        job.screening,
                    )?),
                }
            }
            Integrals::Direct => Operators {
                coulomb: Repulsion::Direct(Direct::new(ctx, job.basis, job.screening)?),
                long_range: Repulsion::Direct(attenuated::direct(
                    ctx,
                    job.basis,
                    attenuation,
                    job.screening,
                )?),
            },
        };
        // Validates the two fractions.
        Hybrid::new(
            &operators.coulomb,
            &operators.long_range,
            split.short_range,
            split.long_range,
        )?;

        let grid = MolecularGrid::build(ctx, job.mol, job.grid)?;
        let semilocal = XcIntegrator::semilocal_part(ctx, functional, grid, job.basis)?;
        let vv10 = match nonlocal {
            Some(parameters) => Some(Vv10::new(
                ctx,
                job.mol,
                job.basis,
                Parameters::new(parameters.b, parameters.c)?,
                job.nonlocal_grid,
            )?),
            None => None,
        };
        Ok(Self {
            job: *job,
            overlap,
            core,
            operators,
            split,
            nonlocal,
            term: Term {
                semilocal,
                nonlocal: vv10,
            },
            nuclear: job.mol.nuclear_repulsion()?,
        })
    }

    fn hybrid(&self) -> Result<Hybrid<'_>> {
        Hybrid::new(
            &self.operators.coulomb,
            &self.operators.long_range,
            self.split.short_range,
            self.split.long_range,
        )
    }

    /// The overlap matrix of the basis.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// Grid points of the semilocal quadrature.
    #[must_use]
    pub fn points(&self) -> usize {
        self.term.semilocal.points()
    }

    /// Grid points of the nonlocal double sum; zero without one.
    #[must_use]
    pub fn nonlocal_points(&self) -> usize {
        self.term.nonlocal.as_ref().map_or(0, Vv10::points)
    }

    /// The energy functional and its derivative at any density: every term
    /// assembled here, not by the SCF driver.
    ///
    /// # Errors
    /// Propagates the providers' and the quadratures' validation of the
    /// density, memory admission and cancellation.
    pub fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluation> {
        let hybrid = self.hybrid()?;
        let term = self.term.value(ctx, density)?;
        let (one_electron, coulomb, exact_exchange, fock) = match density {
            Density::Restricted(total) => {
                let (j, k) = hybrid.build_jk(ctx, total)?;
                let Contribution::Restricted(potential) = &term.fock else {
                    return Err(QError::Internal {
                        location: "range_separated::evaluate".into(),
                        message: "a restricted density produced a spin-resolved potential".into(),
                    });
                };
                (
                    trace_product(total, &self.core),
                    0.5 * trace_product(total, &j),
                    -0.25 * trace_product(total, &k),
                    Contribution::Restricted(
                        self.core
                            .axpy(1.0, &j)?
                            .axpy(-0.5, &k)?
                            .axpy(1.0, potential)?,
                    ),
                )
            }
            Density::Unrestricted { alpha, beta } => {
                let total = alpha.axpy(1.0, beta)?;
                let (ja, ka, jb, kb) = hybrid.build_jk_pair(ctx, alpha, beta)?;
                let j = ja.axpy(1.0, &jb)?;
                let base = self.core.axpy(1.0, &j)?;
                (
                    trace_product(&total, &self.core),
                    0.5 * trace_product(&total, &j),
                    -0.5 * (trace_product(alpha, &ka) + trace_product(beta, &kb)),
                    Contribution::Unrestricted {
                        alpha: base.axpy(-1.0, &ka)?.axpy(1.0, term.fock.alpha())?,
                        beta: base.axpy(-1.0, &kb)?.axpy(1.0, term.fock.beta())?,
                    },
                )
            }
        };
        Ok(Evaluation {
            energy_total: one_electron
                + coulomb
                + exact_exchange
                + term.semilocal
                + term.nonlocal
                + self.nuclear,
            one_electron,
            coulomb,
            exact_exchange,
            semilocal: term.semilocal,
            nonlocal: term.nonlocal,
            fock,
        })
    }

    /// Transient storage one evaluation of the contribution reserves.
    fn contribution_workspace_bytes(&self) -> Result<u64> {
        // The semilocal quadrature reserves its block scratch, a function of
        // the basis alone. The per-point figure it reserved before it was
        // blocked is kept as a floor, so the admission of a job that fitted
        // then is the same now.
        let semilocal = quadrature_workspace_bytes_with_kinetic(self.term.semilocal.points())?
            .max(scf_workspace_bytes_with_kinetic(self.job.basis, true)?);
        let nonlocal = self.term.nonlocal.as_ref().map_or(0, Vv10::workspace_bytes);
        let n = self.job.basis.n_functions() as u64;
        // The densities and potentials the term forms on the way.
        let matrices = n.saturating_mul(n).saturating_mul(8 * 6);
        semilocal
            .checked_add(nonlocal)
            .and_then(|bytes| bytes.checked_add(matrices))
            .ok_or_else(|| invalid("workspace", "contribution workspace size overflow"))
    }

    /// Transient storage one Fock build of the provider checks.
    fn provider_workspace_bytes(&self) -> u64 {
        let n = self.job.basis.n_functions() as u64;
        let matrix = n.saturating_mul(n).saturating_mul(8);
        match self.job.integrals {
            // The mixed exchange matrices beside the builders' outputs.
            Integrals::Dense => matrix.saturating_mul(8),
            // One group of per-task accumulators for two densities.
            Integrals::Direct => matrix
                .saturating_mul(4 * qemicore_ints::direct::GROUP as u64)
                .saturating_add(matrix.saturating_mul(8)),
        }
    }

    /// Converge the SCF through the shared finite-basis driver.
    ///
    /// # Errors
    /// Everything the driver refuses (Newton or stability modes on, a guess
    /// of the wrong shape, exhausted iterations), memory exhaustion and
    /// cancellation.
    pub fn solve(&self, ctx: &Ctx) -> Result<Outcome> {
        ctx.check_cancelled()?;
        let hybrid = self.hybrid()?;
        let hamiltonian = Hamiltonian {
            overlap: &self.overlap,
            core: &self.core,
            interaction: &hybrid,
            constant: Energy::hartree(self.nuclear),
        };
        let mut scf = self.job.scf;
        scf.provider_workspace_bytes = scf
            .provider_workspace_bytes
            .checked_add(self.provider_workspace_bytes())
            .ok_or_else(|| invalid("workspace", "provider workspace size overflow"))?;
        let settings = contributed::Settings {
            scf,
            contribution_workspace_bytes: self.contribution_workspace_bytes()?,
        };
        let occupation = self.job.mol.occupation()?;
        let state = match self.job.reference {
            Reference::Restricted => Converged::Restricted(
                contributed::run_rhf(
                    ctx,
                    hamiltonian,
                    occupation.alpha,
                    settings,
                    self.job.guess.map(|g| g[0]),
                    &self.term,
                )?
                .scf,
            ),
            Reference::Unrestricted => Converged::Unrestricted(
                contributed::run_uhf(
                    ctx,
                    hamiltonian,
                    occupation,
                    settings,
                    self.job.guess,
                    &self.term,
                )?
                .scf,
            ),
        };
        self.outcome(ctx, state)
    }
}

/// A [`Hybrid`] as the molecular drivers take it
/// ([`qemicore_scf::provider`]), under `identity`.
///
/// The one way this crate hands a [`Hybrid`] to those drivers, because the
/// statement that matters is fixed here and not left to a caller: the
/// exchange is **weighted** — `c_SR K + (c_LR − c_SR) K^LR` already — so the
/// driver keeps it whole and refuses any contribution beside it that asks
/// for a fraction of exchange other than one. Also stated: **response** (the
/// general exchange is the same mix of the two operators' general
/// exchanges, so a Newton step differentiates the two-electron energy the
/// Fock builds minimise), and **no native kernel** (the attenuated integrals
/// have no derivative integrals here, so analytic derivatives of a state
/// converged on it are refused).
#[must_use]
pub fn weighted<'a>(
    hybrid: &'a Hybrid<'a>,
    identity: &'a str,
    workspace_bytes: u64,
) -> Interaction<'a> {
    Interaction {
        provider: hybrid,
        identity,
        capabilities: Capabilities {
            exchange: Exchange::Weighted,
            response: true,
            native_kernel: false,
        },
        workspace_bytes,
    }
}

/// What [`run_molecular`] returns: [`run`]'s outcome, and the record of the
/// interaction the molecular driver ran on.
#[derive(Debug, Clone)]
pub struct MolecularOutcome {
    /// Energy, state, independent re-evaluation and budget, as [`run`]
    /// reports them.
    pub outcome: Outcome,
    /// The interaction as the driver recorded it.
    pub provider: Record,
}

impl Prepared<'_> {
    /// What the two-electron interaction of this calculation is, for a
    /// result to record: the split, `ω`, the integral representation and its
    /// screening.
    #[must_use]
    pub fn identity(&self) -> String {
        format!(
            "range-separated exchange {short} K + ({long} - {short}) K[erf(omega r)/r], \
             omega = {omega}, {representation} integrals, Schwarz threshold {threshold:e}",
            short = self.split.short_range,
            long = self.split.long_range,
            omega = self.split.omega,
            representation = match self.job.integrals {
                Integrals::Dense => "dense",
                Integrals::Direct => "direct",
            },
            threshold = self.job.screening.threshold,
        )
    }

    /// Converge the SCF through the molecular drivers
    /// ([`qemicore_scf::provider`]) from the named `guess`.
    ///
    /// The interaction and the contribution are [`Self::solve`]'s — the
    /// [`Hybrid`] provider and the semilocal-plus-nonlocal term, which fits
    /// the contribution trait as it stands — so the energy functional is the
    /// same one and [`Self::evaluate`] re-assembles it afterwards in the same
    /// way. What changes is the iteration around them: an atomic-density
    /// start instead of the core Hamiltonian's, and the Newton rescue, whose
    /// Hessian-vector products come from the provider (the two-electron part
    /// alone; the functional has no kernel here) with the exact gradient.
    /// The job's controls are used as they are; its orbital-frame `guess`
    /// must be `None`. No stability analysis is run in any mode.
    ///
    /// # Errors
    /// As [`Self::solve`], with Newton and stability modes accepted, and
    /// refuses a job that carries orbital-frame guesses.
    pub fn solve_molecular(&self, ctx: &Ctx, guess: InitialGuess) -> Result<MolecularOutcome> {
        ctx.check_cancelled()?;
        if self.job.guess.is_some() {
            return Err(invalid(
                "guess",
                "the molecular drivers start from a named guess; orbital frames are the \
                 finite-basis driver's, through `solve`",
            ));
        }
        ctx.memory().check(self.contribution_workspace_bytes()?)?;
        let hybrid = self.hybrid()?;
        let identity = self.identity();
        let workspace = self
            .job
            .scf
            .provider_workspace_bytes
            .checked_add(self.provider_workspace_bytes())
            .ok_or_else(|| invalid("workspace", "provider workspace size overflow"))?;
        let interaction = weighted(&hybrid, &identity, workspace);
        let settings = provider::molecular_settings(self.job.scf, guess);
        let engine = MdEngine::new();
        let (state, record) = match self.job.reference {
            Reference::Restricted => {
                let run = provider::run_rhf(
                    ctx,
                    self.job.mol,
                    self.job.basis,
                    &engine,
                    settings,
                    interaction,
                    Some(&self.term),
                )?;
                (Converged::Restricted(run.scf), run.provider)
            }
            Reference::Unrestricted => {
                let run = provider::run_uhf(
                    ctx,
                    self.job.mol,
                    self.job.basis,
                    &engine,
                    settings,
                    interaction,
                    Some(&self.term),
                )?;
                (Converged::Unrestricted(run.scf), run.provider)
            }
        };
        Ok(MolecularOutcome {
            outcome: self.outcome(ctx, state)?,
            provider: record,
        })
    }

    /// The converged state with the functional re-assembled at its density.
    fn outcome(&self, ctx: &Ctx, state: Converged) -> Result<Outcome> {
        let evaluation = self.evaluate(ctx, &state.density())?;
        let mut budget = state.budget().clone();
        budget.omitted.extend(
            [
                "exchange-correlation quadrature error of the semilocal part",
                "quadrature error of the nonlocal correlation double sum",
                "Schwarz screening of the Coulomb and long-range integrals",
                "the method error of the density functional",
            ]
            .map(str::to_owned),
        );
        Ok(Outcome {
            energy_total: state.energy_total(),
            state,
            evaluation,
            functional: self.term.semilocal.name(),
            range_separation: self.split,
            nonlocal_correlation: self.nonlocal,
            points: self.points(),
            nonlocal_points: self.nonlocal_points(),
            budget,
        })
    }
}

/// [`run`] through the molecular SCF drivers: the same functional, the same
/// interaction and contribution, started from `guess` with the Newton rescue
/// available. See [`Prepared::solve_molecular`].
///
/// # Errors
/// As [`Prepared::new`] and [`Prepared::solve_molecular`].
pub fn run_molecular(
    ctx: &Ctx,
    functional: Box<dyn Functional>,
    job: &Job<'_>,
    guess: InitialGuess,
) -> Result<MolecularOutcome> {
    Prepared::new(ctx, functional, job)?.solve_molecular(ctx, guess)
}

/// Converge a Kohn–Sham single point for a range-separated hybrid.
///
/// The functional must declare its exact-exchange split
/// ([`Functional::range_separation`]); if it also declares nonlocal
/// correlation ([`Functional::nonlocal_correlation`]) that is added on
/// `job.nonlocal_grid`. The iteration is the shared finite-basis driver's,
/// unchanged.
///
/// # Errors
/// As [`Prepared::new`] and [`Prepared::solve`].
pub fn run(ctx: &Ctx, functional: Box<dyn Functional>, job: &Job<'_>) -> Result<Outcome> {
    Prepared::new(ctx, functional, job)?.solve(ctx)
}
