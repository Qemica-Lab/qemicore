//! Single-site dynamical mean-field theory of a one-band lattice model, at
//! zero temperature ([`run`]) or at a physical one ([`run_thermal`]), with the
//! impurity behind a solver trait (quantum impurity solvers inside a DMFT
//! loop).
//!
//! # The loop
//!
//! For a lattice with non-interacting levels `ε_k`, local level `ε₀` (their
//! mean), on-site repulsion `U` and chemical potential `μ`, on the Matsubara
//! grid `ω_n = (2n + 1)π/β`:
//!
//! 1. the local Green's function of the lattice with the current local
//!    self-energy, `G_loc(iω) = (1/N) Σ_k [iω + μ − ε_k − Σ(iω)]⁻¹` — a sum
//!    over the cluster's k points, or for the Bethe lattice of half-bandwidth
//!    `D` the closed form `G_loc = 2 [ζ − (ζ² − D²)^½] / D²` with
//!    `ζ = iω + μ − ε₀ − Σ`;
//! 2. the hybridisation the impurity must feel,
//!    `Δ(iω) = iω + μ − ε₀ − Σ(iω) − 1/G_loc(iω)`;
//! 3. a **discrete bath** of `n_b` levels fitted to it ([`fit_bath`]):
//!    `Δ_fit(iω) = Σ_l V_l²/(iω − ε_l)` minimising
//!    `(1/M) Σ_{n<M} ω_n^{−κ} |Δ_fit(iω_n) − Δ(iω_n)|²` over the lowest `M`
//!    frequencies by Levenberg–Marquardt (`crate::fit`), from the previous
//!    iteration's bath, and at the first iteration from levels evenly spaced
//!    over `[−2m, 2m]` with equal couplings `m/√n_b`, `m²` being the second
//!    moment of the level distribution (`D²/4` for the Bethe lattice);
//! 4. the impurity model `(ε₀ − μ, U, {ε_l, V_l})` handed to the
//!    [`ImpuritySolver`] — exact diagonalisation by default
//!    ([`crate::impurity`]) — which returns `G_imp` and
//!    `Σ = iω − (ε₀ − μ) − Δ_fit − 1/G_imp`;
//! 5. the largest change of `Σ` over the grid; below
//!    [`Settings::convergence`] the loop has converged, otherwise the new
//!    `Σ` is mixed into the old with weight [`Settings::mixing`].
//!
//! The first self-energy is the constant `U/2`, the Hartree value at half
//! filling. Without interaction the solver returns `Σ = 0` whatever the
//! bath, step 1 is then the lattice's own Green's function, and the loop
//! stops after one iteration.
//!
//! The chemical potential is an input and the filling an output; no search
//! for a target filling is made.
//!
//! # Temperature
//!
//! [`run`] works at zero temperature: `β` is a fictitious inverse
//! temperature, the solver finds the impurity's ground state and the grid only
//! samples its functions. [`run_thermal`] reads the same grid's `β` as the
//! physical inverse temperature: the Matsubara frequencies are those of
//! `T = 1/β`, the bath is fitted on them, and every impurity solve is a thermal
//! one ([`qemicore_wannier::solver::Temperature::Finite`] handed to a
//! [`Solver`] through [`AsImpurity`]), so the Green's function, the filling,
//! the double occupancy and the kinetic energy are thermal averages. The loop
//! itself is the same code: [`run`]'s results are unchanged to the bit. The
//! classical default, exact diagonalisation, does it by a Lehmann sum over
//! every state of the impurity's Fock space
//! ([`qemicore_wannier::active_ed::thermal`]); a solver that does not do
//! finite temperatures refuses the loop by name.
//!
//! # Observables
//!
//! * the double occupancy and the filling, from the impurity ground state;
//! * the quasiparticle weight from the first Matsubara frequency,
//!   `Z = [1 − Im Σ(iω₀)/ω₀]⁻¹` — an estimate of the slope at zero that is
//!   as good as `ω₀ = π/β` is small;
//! * the energy per site `ε₀ n + E_kin + U⟨n↑n↓⟩`, with the kinetic energy
//!   taken as half the impurity's hybridisation energy,
//!   `E_kin = ½ ⟨Σ_lσ V_l (d†c_l + c†_l d)⟩`. For the impurity that is
//!   `T Σ_nσ Δ_fit(iω_n) G_imp(iω_n)` exactly, and the lattice's kinetic
//!   energy is the same sum with `Δ` and `G_loc`; the two agree at
//!   self-consistency up to the bath-fit residual. No Matsubara sum is
//!   truncated to obtain it.
//!
//! # Error terms
//!
//! Every result carries the bath-fit residual (the bath-discretisation
//! term: the largest `|Δ_fit − Δ|` over the fitted frequencies) and the
//! last change of the self-energy as measured numbers, and the bath-size
//! term without a number. [`bath_term`] turns two bath sizes into a
//! measured one.
//!
//! # What is not here
//!
//! One orbital, one site: multi-orbital and cluster DMFT are refused by
//! name, as is a lattice with inter-site interaction. No real-frequency
//! spectra of the lattice, no search for the filling, no broken-symmetry
//! solutions. At a finite temperature the impurity is limited to the thermal
//! solver's dense ceiling (six orbitals: five bath levels), and the energy per
//! site is the internal energy, not the free energy.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;

use crate::fit::{self, Controls};
use crate::impurity::{
    self, Handoff, ImpurityModel, ImpuritySolution, ImpuritySolver, Matsubara, reciprocal,
};
use crate::lattice::{self, Basis, ErrorTerm, Lattice};
use crate::scf::ScfSettings;
use qemicore_wannier::solver::Temperature;
use qemicore_wannier::solver::{AsImpurity, Identity, Problem as SolverProblem, Solution, Solver};
use std::sync::Mutex;

/// Jacobians one bath fit may take.
pub const FIT_STEPS: u32 = 400;

/// Largest parameter change at which a bath fit stops.
pub const FIT_STEP_TOLERANCE: f64 = 1e-11;

/// Central-difference step of the bath fit, relative to `max(1, |x|)`.
pub const FIT_DIFFERENCE: f64 = 1e-6;

/// The non-interacting lattice a DMFT loop embeds the impurity in.
#[derive(Debug, Clone, PartialEq)]
pub enum LatticeGreen {
    /// The Bethe lattice of infinite coordination: a semicircular density of
    /// states of half-bandwidth `D = 2t`, centred on the local level.
    Bethe {
        /// The half-bandwidth `D`.
        half_bandwidth: f64,
    },
    /// The levels of a finite cluster's mesh, each k point with equal weight.
    Levels {
        /// `ε_k`, in any order.
        energies: Vec<f64>,
    },
}

/// A one-band DMFT problem.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// The lattice.
    pub lattice: LatticeGreen,
    /// The local level `ε₀`: the mean of the lattice's levels.
    pub local_level: f64,
    /// The on-site repulsion `U`.
    pub interaction: f64,
    /// The chemical potential `μ`. Half filling of a particle–hole symmetric
    /// lattice is `ε₀ + U/2`.
    pub chemical_potential: f64,
    /// Error terms the model arrived with, unchanged.
    pub inherited: Vec<ErrorTerm>,
}

impl Problem {
    /// The Bethe lattice with its band centred at zero.
    #[must_use]
    pub fn bethe(half_bandwidth: f64, interaction: f64, chemical_potential: f64) -> Self {
        Self {
            lattice: LatticeGreen::Bethe { half_bandwidth },
            local_level: 0.0,
            interaction,
            chemical_potential,
            inherited: Vec::new(),
        }
    }

    /// The second moment of the level distribution about the local level.
    fn second_moment(&self) -> f64 {
        match &self.lattice {
            LatticeGreen::Bethe { half_bandwidth } => 0.25 * half_bandwidth * half_bandwidth,
            LatticeGreen::Levels { energies } => {
                let mut acc = 0.0;
                for e in energies {
                    acc += (e - self.local_level) * (e - self.local_level);
                }
                acc / energies.len().max(1) as f64
            }
        }
    }

    /// `G_loc` for the self-energy value `sigma` at `iω`.
    fn local_green(&self, omega: f64, sigma: Complex) -> Complex {
        let zeta = Complex::new(self.chemical_potential, omega) - sigma;
        match &self.lattice {
            LatticeGreen::Bethe { half_bandwidth } => {
                let z = zeta - Complex::real(self.local_level);
                if *half_bandwidth == 0.0 {
                    return reciprocal(z);
                }
                let d2 = half_bandwidth * half_bandwidth;
                let mut root = square_root(z * z - Complex::real(d2));
                if root.im * z.im < 0.0 {
                    root = -root;
                }
                (z - root).scale(2.0 / d2)
            }
            LatticeGreen::Levels { energies } => {
                let mut acc = Complex::ZERO;
                for e in energies {
                    acc += reciprocal(zeta - Complex::real(*e));
                }
                acc.scale(1.0 / energies.len().max(1) as f64)
            }
        }
    }

    fn validate(&self) -> Result<()> {
        let finite = self.local_level.is_finite()
            && self.interaction.is_finite()
            && self.chemical_potential.is_finite();
        let lattice = match &self.lattice {
            LatticeGreen::Bethe { half_bandwidth } => {
                half_bandwidth.is_finite() && *half_bandwidth >= 0.0
            }
            LatticeGreen::Levels { energies } => {
                !energies.is_empty() && energies.iter().all(|e| e.is_finite())
            }
        };
        if finite && lattice {
            Ok(())
        } else {
            Err(impurity::invalid(
                "embed.dmft.problem",
                "the levels, the local level, the repulsion and the chemical potential must be \
                 finite, the half-bandwidth not negative and the level list not empty"
                    .into(),
            ))
        }
    }
}

/// The principal square root of a complex number.
fn square_root(w: Complex) -> Complex {
    let r = w.abs();
    let re = (0.5 * (r + w.re)).max(0.0).sqrt();
    let im = (0.5 * (r - w.re)).max(0.0).sqrt();
    Complex::new(re, if w.im < 0.0 { -im } else { im })
}

/// The DMFT problem of a one-orbital lattice model at chemical potential
/// `chemical_potential`: its levels on the cluster's mesh and its on-site
/// repulsion.
///
/// # Errors
/// [`QError::Unsupported`] for more than one orbital per cell and for an
/// inter-site interaction; everything [`crate::lattice::bands`] refuses.
pub fn problem(ctx: &Ctx, lattice: &Lattice, chemical_potential: f64) -> Result<Problem> {
    lattice.validate()?;
    if lattice.orbitals != 1 {
        return Err(QError::Unsupported {
            what: format!(
                "DMFT of a cell with {} orbitals: multi-orbital and cluster DMFT",
                lattice.orbitals
            ),
            hint: Some(
                "only the single-site, single-orbital impurity is implemented; a merged cell \
                 or a multi-band model needs a matrix-valued hybridisation and its bath fit"
                    .into(),
            ),
        });
    }
    if lattice
        .interaction
        .intersite
        .iter()
        .any(|term| term.values.iter().any(|v| *v != 0.0))
    {
        return Err(QError::Unsupported {
            what: "DMFT of a lattice with inter-site interaction".into(),
            hint: Some(
                "single-site DMFT has a local interaction only; extended DMFT is not implemented"
                    .into(),
            ),
        });
    }
    let energies = lattice::bands(ctx, lattice)?.levels();
    let mut mean = 0.0;
    for e in &energies {
        mean += e;
    }
    mean /= energies.len() as f64;
    Ok(Problem {
        lattice: LatticeGreen::Levels { energies },
        local_level: mean,
        interaction: lattice.interaction.density[0],
        chemical_potential,
        inherited: lattice.inherited.clone(),
    })
}

/// Settings of a DMFT loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Bath levels `n_b`.
    pub bath_orbitals: usize,
    /// The Matsubara grid: the fictitious `β`, in inverse units of the
    /// model's energies, and the number of frequencies.
    pub grid: Matsubara,
    /// The lowest frequencies the bath is fitted on, `M`; at most the grid.
    pub fit_frequencies: usize,
    /// The exponent `κ` of the fit weight `ω_n^{−κ}`: zero weighs every
    /// frequency alike, one favours the low ones.
    pub fit_weight_power: f64,
    /// Constrain the bath to particle–hole symmetry: levels in pairs `±ε`
    /// with equal couplings, and for an odd bath one level at zero. Accepted
    /// only where the problem has the symmetry — `μ = ε₀ + U/2` and a level
    /// distribution symmetric about `ε₀` — and refused otherwise. It removes
    /// the drift a finite bath otherwise shows near and beyond the Mott
    /// transition, where an unconstrained fit trades the symmetry for a
    /// slightly smaller residual.
    pub particle_hole_symmetric: bool,
    /// Weight of the new self-energy at each iteration, in `(0, 1]`.
    pub mixing: f64,
    /// Largest change of the self-energy over the grid at convergence.
    pub convergence: f64,
    /// Impurity solves allowed.
    pub max_iterations: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bath_orbitals: 5,
            grid: Matsubara {
                beta: 100.0,
                count: 256,
            },
            fit_frequencies: 128,
            fit_weight_power: 1.0,
            particle_hole_symmetric: false,
            mixing: 0.7,
            convergence: 1e-5,
            max_iterations: 100,
        }
    }
}

/// A discrete bath and how well it reproduces its target.
#[derive(Debug, Clone, PartialEq)]
pub struct BathFit {
    /// The levels `ε_l`.
    pub levels: Vec<f64>,
    /// The couplings `V_l`.
    pub couplings: Vec<f64>,
    /// `[(1/M) Σ ω_n^{−κ} |Δ_fit − Δ|²]^½`.
    pub residual: f64,
    /// Largest `|Δ_fit(iω_n) − Δ(iω_n)|` over the fitted frequencies.
    pub largest_deviation: f64,
    /// Jacobians the fit took.
    pub steps: u32,
    /// Whether the fit stopped on its own rather than at its step limit.
    pub converged: bool,
}

/// One iteration of the loop.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// Largest change of the self-energy over the grid.
    pub change: f64,
    /// The bath fit's largest deviation.
    pub fit_deviation: f64,
    /// `Z` from the solver's self-energy.
    pub quasiparticle_weight: f64,
    /// `⟨n↑ n↓⟩` on the impurity.
    pub double_occupancy: f64,
    /// `⟨n↑ + n↓⟩` on the impurity.
    pub filling: f64,
}

/// What a DMFT loop produced.
#[derive(Debug, Clone)]
pub struct DmftResult {
    /// Whether the self-energy stopped changing within the iteration limit.
    pub converged: bool,
    /// Every iteration, in order.
    pub history: Vec<Iteration>,
    /// The Matsubara frequencies `ω_n`.
    pub frequencies: Vec<f64>,
    /// The local self-energy `Σ(iω_n)`.
    pub self_energy: Vec<Complex>,
    /// The lattice's local Green's function with that self-energy.
    pub green_local: Vec<Complex>,
    /// The impurity's Green's function from the last solve.
    pub green_impurity: Vec<Complex>,
    /// The hybridisation the last bath was fitted to.
    pub hybridisation: Vec<Complex>,
    /// The last bath.
    pub bath: BathFit,
    /// The last impurity model.
    pub impurity: ImpurityModel,
    /// The last impurity solution.
    pub solution: ImpuritySolution,
    /// `Z = [1 − Im Σ(iω₀)/ω₀]⁻¹`.
    pub quasiparticle_weight: f64,
    /// `⟨n↑ n↓⟩`.
    pub double_occupancy: f64,
    /// Electrons per site.
    pub filling: f64,
    /// `½ ⟨H_hyb⟩` of the impurity.
    pub kinetic_energy: f64,
    /// `U ⟨n↑ n↓⟩`.
    pub potential_energy: f64,
    /// `ε₀ n + E_kin + U⟨n↑n↓⟩`.
    pub energy_per_site: f64,
    /// The typed terms listed in the module docs.
    pub errors: Vec<ErrorTerm>,
    /// Terms the model arrived with, unchanged.
    pub inherited: Vec<ErrorTerm>,
    /// [`Temperature::Zero`] for [`run`], whose grid's `β` is fictitious;
    /// the physical temperature for [`run_thermal`].
    pub temperature: Temperature,
}

impl DmftResult {
    /// The result, or the refusal a loop that did not converge is owed where
    /// a number is about to be used.
    ///
    /// # Errors
    /// [`QError::ScfNoConvergence`] with the last change of the self-energy.
    pub fn require_converged(&self) -> Result<&Self> {
        if self.converged {
            return Ok(self);
        }
        Err(QError::ScfNoConvergence {
            iterations: u32::try_from(self.history.len()).unwrap_or(u32::MAX),
            residual: self.history.last().map_or(f64::NAN, |step| step.change),
            threshold: f64::NAN,
            stage: "embed/dmft".into(),
        })
    }

    /// The last impurity problem as the quantum stack consumes it; see
    /// [`crate::impurity::handoff`].
    ///
    /// # Errors
    /// As [`crate::impurity::handoff`].
    pub fn handoff(&self, ctx: &Ctx, settings: ScfSettings) -> Result<Handoff> {
        impurity::handoff(ctx, &self.impurity, &self.solution, settings)
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/dmft".into(),
        message,
    }
}

/// `Z` from the first Matsubara frequency.
fn weight(grid: Matsubara, self_energy: &[Complex]) -> f64 {
    1.0 / (1.0 - self_energy[0].im / grid.frequency(0))
}

/// The bath a parameter vector stands for: every level and coupling, or for
/// a symmetric bath one level and one coupling per pair `±ε` and the coupling
/// of the level at zero of an odd bath.
fn expanded(x: &[f64], bath: usize, symmetric: bool) -> (Vec<f64>, Vec<f64>) {
    if !symmetric {
        return (x[..bath].to_vec(), x[bath..].to_vec());
    }
    let pairs = bath / 2;
    let mut levels = vec![0.0; bath];
    let mut couplings = vec![0.0; bath];
    for p in 0..pairs {
        levels[p] = x[p];
        levels[bath - 1 - p] = -x[p];
        couplings[p] = x[pairs + p];
        couplings[bath - 1 - p] = x[pairs + p];
    }
    if bath % 2 == 1 {
        couplings[pairs] = x[2 * pairs];
    }
    (levels, couplings)
}

/// The parameter vector of a bath; a symmetric one is read from the
/// antisymmetric part of the levels and the mean magnitude of the couplings.
fn reduced(levels: &[f64], couplings: &[f64], symmetric: bool) -> Vec<f64> {
    if !symmetric {
        return levels.iter().chain(couplings).copied().collect();
    }
    let bath = levels.len();
    let pairs = bath / 2;
    let mut x = Vec::with_capacity(bath);
    for p in 0..pairs {
        x.push(0.5 * (levels[p] - levels[bath - 1 - p]));
    }
    for p in 0..pairs {
        x.push(0.5 * (couplings[p].abs() + couplings[bath - 1 - p].abs()));
    }
    if bath % 2 == 1 {
        x.push(couplings[pairs]);
    }
    x
}

/// Fit a discrete bath to `target`, the hybridisation on the lowest
/// `target.len()` frequencies of `grid`, starting from `levels` and
/// `couplings`. With `symmetric` the bath is constrained to particle–hole
/// symmetry (see [`Settings::particle_hole_symmetric`]).
///
/// The objective and the minimiser are those of the module docs. The fit is
/// local: it returns the minimum the starting point leads to.
///
/// # Errors
/// [`QError::InvalidInput`] for a start whose lists disagree, more
/// frequencies than the grid has, or a weight exponent that is not finite;
/// [`QError::Numeric`] for a target that is not finite; cancellation.
pub fn fit_bath(
    ctx: &Ctx,
    target: &[Complex],
    grid: Matsubara,
    levels: &[f64],
    couplings: &[f64],
    weight_power: f64,
    symmetric: bool,
) -> Result<BathFit> {
    grid.validate()?;
    let bath = levels.len();
    if couplings.len() != bath
        || target.is_empty()
        || target.len() > grid.count
        || !weight_power.is_finite()
    {
        return Err(impurity::invalid(
            "embed.dmft.fit",
            "a bath fit needs one coupling per level, between one and the grid's number of \
             frequencies, and a finite weight exponent"
                .into(),
        ));
    }
    if target
        .iter()
        .any(|z| !(z.re.is_finite() && z.im.is_finite()))
    {
        return Err(numeric("the hybridisation to fit is not finite".into()));
    }
    let points = target.len();
    let weights: Vec<f64> = (0..points)
        .map(|n| (grid.frequency(n).powf(-weight_power) / points as f64).sqrt())
        .collect();
    let model = |levels: &[f64], couplings: &[f64], n: usize| -> Complex {
        let z = Complex::new(0.0, grid.frequency(n));
        let mut acc = Complex::ZERO;
        for (level, coupling) in levels.iter().zip(couplings) {
            acc += reciprocal(z - Complex::real(*level)).scale(coupling * coupling);
        }
        acc
    };
    let mut residual = |x: &[f64]| -> Result<Option<Vec<f64>>> {
        let (levels, couplings) = expanded(x, bath, symmetric);
        let mut r = Vec::with_capacity(2 * points);
        for (n, (wanted, weight)) in target.iter().zip(&weights).enumerate() {
            let difference = model(&levels, &couplings, n) - *wanted;
            r.push(weight * difference.re);
            r.push(weight * difference.im);
        }
        Ok(r.iter().all(|v| v.is_finite()).then_some(r))
    };
    let fitted = fit::minimise(
        ctx,
        &reduced(levels, couplings, symmetric),
        Controls {
            max_steps: FIT_STEPS,
            step_tolerance: FIT_STEP_TOLERANCE,
            difference: FIT_DIFFERENCE,
        },
        &mut residual,
    )?;
    let (levels, couplings) = expanded(&fitted.parameters, bath, symmetric);
    let mut largest_deviation = 0.0_f64;
    for (n, wanted) in target.iter().enumerate() {
        largest_deviation = largest_deviation.max((model(&levels, &couplings, n) - *wanted).abs());
    }
    Ok(BathFit {
        levels,
        couplings,
        residual: fitted.cost.sqrt(),
        largest_deviation,
        steps: fitted.steps,
        converged: fitted.converged,
    })
}

/// Refuse the particle–hole constraint on a problem without the symmetry.
fn check_symmetry(problem: &Problem) -> Result<()> {
    let scale = problem.interaction.abs().max(1.0);
    let centred = (problem.chemical_potential - problem.local_level - 0.5 * problem.interaction)
        .abs()
        <= 1e-10 * scale;
    let mirrored = match &problem.lattice {
        LatticeGreen::Bethe { .. } => true,
        LatticeGreen::Levels { energies } => {
            let mut sorted = energies.clone();
            sorted.sort_by(f64::total_cmp);
            let width = sorted
                .iter()
                .fold(1.0_f64, |m, e| m.max((e - problem.local_level).abs()));
            sorted
                .iter()
                .zip(sorted.iter().rev())
                .all(|(low, high)| (low + high - 2.0 * problem.local_level).abs() <= 1e-9 * width)
        }
    };
    if centred && mirrored {
        return Ok(());
    }
    Err(impurity::invalid(
        "embed.dmft.particle_hole_symmetric",
        "a particle-hole symmetric bath was asked for a problem without the symmetry: it needs \
         the chemical potential at the local level plus U/2 and levels symmetric about the \
         local level"
            .into(),
    ))
}

fn check_settings(settings: &Settings) -> Result<()> {
    settings.grid.validate()?;
    if settings.fit_frequencies == 0
        || settings.fit_frequencies > settings.grid.count
        || !settings.fit_weight_power.is_finite()
        || !(settings.mixing > 0.0 && settings.mixing <= 1.0)
        || !(settings.convergence.is_finite() && settings.convergence > 0.0)
        || settings.max_iterations == 0
    {
        return Err(impurity::invalid(
            "embed.dmft.settings",
            "the fit needs between one and the grid's number of frequencies and a finite \
             weight exponent; the mixing must lie in (0, 1], the convergence be positive and \
             finite, and at least one iteration be allowed"
                .into(),
        ));
    }
    if 1 + settings.bath_orbitals > impurity::MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "a bath of {} orbitals; with the impurity the exact-diagonalisation ceiling is \
                 {} orbitals",
                settings.bath_orbitals,
                impurity::MAX_ORBITALS
            ),
            hint: Some("use a smaller bath".into()),
        });
    }
    Ok(())
}

/// The bath-size term from two loops on one problem with different baths:
/// the change of the energy per site between them, with the changes of `Z`
/// and of the double occupancy in its detail. A measured difference, not a
/// bound.
#[must_use]
pub fn bath_term(smaller: &DmftResult, larger: &DmftResult) -> ErrorTerm {
    ErrorTerm {
        name: "bath.size",
        value: Some((larger.energy_per_site - smaller.energy_per_site).abs()),
        unit: "energy per site",
        basis: Basis::Measured,
        detail: format!(
            "baths of {} and {} levels: energy per site {:.8} and {:.8}, Z {:.6} and {:.6}, \
             double occupancy {:.6} and {:.6}; a measured change, not a bound",
            smaller.bath.levels.len(),
            larger.bath.levels.len(),
            smaller.energy_per_site,
            larger.energy_per_site,
            smaller.quasiparticle_weight,
            larger.quasiparticle_weight,
            smaller.double_occupancy,
            larger.double_occupancy
        ),
    }
}

/// Run a DMFT loop on `problem`, the impurity solved by `solver`.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed problem or settings out of
/// range; [`QError::Unsupported`] for a bath above the solver's ceiling;
/// [`QError::Numeric`] for a hybridisation or self-energy that is not
/// finite; whatever the solver raises; [`QError::Cancelled`]. A loop that
/// reaches its iteration limit is **not** an error: the result is returned
/// with `converged = false` and its history.
pub fn run(
    ctx: &Ctx,
    problem: &Problem,
    settings: Settings,
    solver: &dyn ImpuritySolver,
) -> Result<DmftResult> {
    iterate(ctx, problem, settings, solver, Temperature::Zero)
}

/// A [`Solver`] asked every question at one finite temperature, keeping the
/// error terms of its last answer.
struct AtTemperature<'a> {
    solver: &'a dyn Solver,
    beta: f64,
    errors: Mutex<Vec<ErrorTerm>>,
}

impl AtTemperature<'_> {
    fn heated(&self, problem: &SolverProblem) -> SolverProblem {
        let mut out = problem.clone();
        out.temperature = Temperature::Finite { beta: self.beta };
        out
    }
}

impl Solver for AtTemperature<'_> {
    fn identity(&self) -> Identity {
        self.solver.identity()
    }

    fn admits(&self, problem: &SolverProblem) -> Result<()> {
        self.solver.admits(&self.heated(problem))
    }

    fn solve(&self, ctx: &Ctx, problem: &SolverProblem) -> Result<Solution> {
        let solution = self.solver.solve(ctx, &self.heated(problem))?;
        self.errors
            .lock()
            .map_err(|_| QError::Internal {
                location: "embed/dmft".into(),
                message: "the solver's error terms were poisoned by a panic".into(),
            })?
            .clone_from(&solution.errors);
        Ok(solution)
    }
}

/// Run a DMFT loop on `problem` at the physical temperature `1/β` of the
/// settings' grid, the impurity solved by `solver` at that temperature
/// through [`AsImpurity`].
///
/// The loop is that of [`run`] — the Matsubara grid, the bath fit on it, the
/// self-consistency — with every impurity solve a thermal one: the Green's
/// function, filling, double occupancy and hybridisation energy are thermal
/// averages. The error terms are those of [`run`] with the temperature named
/// in place of the fictitious one, followed by the solver's own terms at the
/// last iteration (for exact diagonalisation, its eigen-residual, Boltzmann
/// cutoff and Lehmann-sum terms).
///
/// # Errors
/// As [`run`]; a solver that refuses a finite temperature (a quantum solver
/// without thermal-state preparation) refuses the loop, by name.
pub fn run_thermal(
    ctx: &Ctx,
    problem: &Problem,
    settings: Settings,
    solver: &dyn Solver,
) -> Result<DmftResult> {
    check_settings(&settings)?;
    let beta = settings.grid.beta;
    let heated = AtTemperature {
        solver,
        beta,
        errors: Mutex::new(Vec::new()),
    };
    let mut result = iterate(
        ctx,
        problem,
        settings,
        &AsImpurity(&heated),
        Temperature::Finite { beta },
    )?;
    let terms = heated.errors.into_inner().map_err(|_| QError::Internal {
        location: "embed/dmft".into(),
        message: "the solver's error terms were poisoned by a panic".into(),
    })?;
    result.errors.extend(terms);
    Ok(result)
}

/// The loop of [`run`] at `temperature`, which names the grid's `β` in the
/// error terms and nothing else: the solver decides what it solves.
#[allow(
    clippy::too_many_lines,
    reason = "the loop and the typed terms of its result, read top to bottom"
)]
fn iterate(
    ctx: &Ctx,
    problem: &Problem,
    settings: Settings,
    solver: &dyn ImpuritySolver,
    temperature: Temperature,
) -> Result<DmftResult> {
    let ctx = ctx.child("embed/dmft");
    ctx.check_cancelled()?;
    problem.validate()?;
    check_settings(&settings)?;
    if settings.particle_hole_symmetric {
        check_symmetry(problem)?;
    }
    let grid = settings.grid;
    let bath = settings.bath_orbitals;
    let frequencies: Vec<f64> = (0..grid.count).map(|n| grid.frequency(n)).collect();
    let level = problem.local_level - problem.chemical_potential;

    let spread = problem.second_moment().sqrt();
    let mut levels: Vec<f64> = (0..bath)
        .map(|l| {
            if bath == 1 {
                0.0
            } else {
                2.0 * spread * (2.0 * l as f64 / (bath - 1) as f64 - 1.0)
            }
        })
        .collect();
    let mut couplings = vec![spread / (bath.max(1) as f64).sqrt(); bath];

    let mut sigma = vec![Complex::real(0.5 * problem.interaction); grid.count];
    let mut history = Vec::new();
    let mut converged = false;
    let mut last = None;
    for _ in 0..settings.max_iterations {
        ctx.check_cancelled()?;
        let mut hybridisation = Vec::with_capacity(grid.count);
        for (omega, value) in frequencies.iter().zip(&sigma) {
            let local = problem.local_green(*omega, *value);
            let delta = Complex::new(-level, *omega) - *value - reciprocal(local);
            if !(delta.re.is_finite() && delta.im.is_finite()) {
                return Err(numeric("the hybridisation is not finite".into()));
            }
            hybridisation.push(delta);
        }
        let fitted = fit_bath(
            &ctx,
            &hybridisation[..settings.fit_frequencies],
            grid,
            &levels,
            &couplings,
            settings.fit_weight_power,
            settings.particle_hole_symmetric,
        )?;
        levels.clone_from(&fitted.levels);
        couplings.clone_from(&fitted.couplings);
        let model = ImpurityModel {
            level,
            interaction: problem.interaction,
            bath_levels: fitted.levels.clone(),
            bath_couplings: fitted.couplings.clone(),
        };
        let solution = solver.solve(&ctx, &model, grid)?;
        if solution.self_energy.len() != grid.count {
            return Err(numeric(format!(
                "the solver returned {} self-energy values on a grid of {}",
                solution.self_energy.len(),
                grid.count
            )));
        }
        let mut change = 0.0_f64;
        for (new, old) in solution.self_energy.iter().zip(&sigma) {
            change = change.max((*new - *old).abs());
        }
        if !change.is_finite() {
            return Err(numeric("the self-energy is not finite".into()));
        }
        history.push(Iteration {
            change,
            fit_deviation: fitted.largest_deviation,
            quasiparticle_weight: weight(grid, &solution.self_energy),
            double_occupancy: solution.double_occupancy,
            filling: solution.occupation,
        });
        let done = change < settings.convergence;
        if done {
            sigma.clone_from(&solution.self_energy);
            converged = true;
        } else {
            for (old, new) in sigma.iter_mut().zip(&solution.self_energy) {
                *old += (*new - *old).scale(settings.mixing);
            }
        }
        last = Some((hybridisation, fitted, model, solution));
        if done {
            break;
        }
    }
    let (hybridisation, fitted, model, solution) = last.ok_or_else(|| QError::Internal {
        location: "embed/dmft".into(),
        message: "no impurity was solved".into(),
    })?;
    let green_local = frequencies
        .iter()
        .zip(&sigma)
        .map(|(omega, value)| problem.local_green(*omega, *value))
        .collect();
    let kinetic_energy = 0.5 * solution.hybridisation_energy;
    let potential_energy = problem.interaction * solution.double_occupancy;
    let last_change = history
        .last()
        .map_or(f64::NAN, |step: &Iteration| step.change);
    let errors = vec![
        ErrorTerm {
            name: "bath.fit_residual",
            value: Some(fitted.largest_deviation),
            unit: "energy",
            basis: Basis::Measured,
            detail: format!(
                "largest |Δ_fit − Δ| over the {} fitted Matsubara frequencies with {} bath \
                 levels at the last iteration (weighted root mean square {:.3e}, weight \
                 ω^-{}){}: the bath-discretisation term",
                settings.fit_frequencies,
                bath,
                fitted.residual,
                settings.fit_weight_power,
                if fitted.converged {
                    ""
                } else {
                    "; the fit stopped at its step limit"
                }
            ),
        },
        ErrorTerm {
            name: "self_consistency.residual",
            value: Some(last_change),
            unit: "energy",
            basis: Basis::Measured,
            detail: format!(
                "largest change of the self-energy over the grid at the last of {} iterations{}",
                history.len(),
                if converged { "" } else { "; not converged" }
            ),
        },
        ErrorTerm {
            name: "bath.size",
            value: None,
            unit: "energy per site",
            basis: Basis::Heuristic,
            detail: "one bath size measures nothing about its own convergence; run a larger \
                     bath and take `bath_term` of the two"
                .into(),
        },
        ErrorTerm {
            name: "green.continued_fraction",
            value: None,
            unit: "1",
            basis: Basis::Heuristic,
            detail: if solution.chains_exhausted {
                format!(
                    "every continued fraction ended by breakdown within {} levels: the exact \
                     Lehmann sum of its sector",
                    solution.chain_steps
                )
            } else {
                format!(
                    "a continued fraction was cut at {} levels; the truncation was not measured",
                    solution.chain_steps
                )
            },
        },
        match temperature {
            Temperature::Zero => ErrorTerm {
                name: "matsubara.fictitious_temperature",
                value: None,
                unit: "energy",
                basis: Basis::Heuristic,
                detail: format!(
                    "zero-temperature functions sampled at ω_n = (2n + 1)π/β with β = {}; the \
                     quasiparticle weight is the slope at ω₀ = {:.4e}, not at zero, and no \
                     extrapolation in β was made",
                    grid.beta,
                    grid.frequency(0)
                ),
            },
            Temperature::Finite { beta } => ErrorTerm {
                name: "matsubara.temperature",
                value: None,
                unit: "energy",
                basis: Basis::Heuristic,
                detail: format!(
                    "the impurity solved at the physical temperature T = 1/β = {:.6e} (β = \
                     {beta}) on the Matsubara frequencies of that temperature; the \
                     quasiparticle weight is the finite-temperature estimate from ω₀ = πT = \
                     {:.4e}, not a slope at zero",
                    1.0 / beta,
                    grid.frequency(0)
                ),
            },
        },
    ];
    ctx.check_cancelled()?;
    Ok(DmftResult {
        converged,
        history,
        quasiparticle_weight: weight(grid, &sigma),
        self_energy: sigma,
        green_local,
        green_impurity: solution.green.clone(),
        hybridisation,
        double_occupancy: solution.double_occupancy,
        filling: solution.occupation,
        kinetic_energy,
        potential_energy,
        energy_per_site: problem.local_level * solution.occupation
            + kinetic_energy
            + potential_energy,
        bath: fitted,
        impurity: model,
        solution,
        frequencies,
        errors,
        inherited: problem.inherited.clone(),
        temperature,
    })
}
