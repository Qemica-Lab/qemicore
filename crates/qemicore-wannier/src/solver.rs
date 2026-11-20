//! One seam for every solver step of the materials pipeline:
//! an active-space or impurity Hamiltonian goes in, its
//! ground state — and on request its lowest states, its one-body density
//! matrix, double occupancies and a Green's function — comes out with the
//! solver's own error terms and identity, and the solver is chosen per step by
//! the crossover verdict with the classical solver as the default.
//!
//! # The traits
//!
//! - [`Solver`] is the general seam: a [`Problem`] (one- and two-body
//!   integrals, the particles, the temperature and what is requested) solved
//!   into a [`Solution`]. Quantum defect embedding hands its effective
//!   Hamiltonians to it, and so may anything else that holds an active space.
//! - [`ImpuritySolver`] is the narrower seam both DMFT loops call
//!   (`qemicore_wannier::dmft` and `qemicore_embed::dmft`): an Anderson
//!   impurity on a Matsubara grid solved into its Green's function and
//!   self-energy. It is kept because both loops and their callers are written
//!   against it; [`AsImpurity`] serves any [`Solver`] through it, so a solver
//!   that implements only the general trait drives a DMFT loop unchanged.
//!
//! [`crate::active_ed::ExactDiagonalisation`] implements both and is the
//! classical default: of the registry, of quantum defect embedding and of
//! `qemicore_embed::dmft`, whose results it reproduces to the bit (it is that
//! crate's solver, moved here). [`Solver::as_impurity`] hands its own impurity
//! route over, so wrapping it in [`AsImpurity`] changes no bit.
//! `qemicore_wannier::dmft::run` defaults to it too.
//!
//! # Choosing a solver
//!
//! A [`Registry`] holds a classical default and any alternatives in order.
//! Given a [`Verdict`] it [selects](Registry::select) one: the default unless
//! the verdict's [`Route`] is [`Route::Quantum`], and then the first quantum
//! alternative that [admits](Solver::admits) the problem; one that refuses is
//! recorded with its reason and the next is tried, and when none admits the
//! default runs. [`Registry::solve`] also falls back when the chosen solver
//! refuses during the solve. Every selection returns a [`Choice`] — the
//! verdict, the solver chosen and every refusal — for the caller to log; a
//! step the quantum route cannot improve runs classically without the user
//! doing anything, and says so.
//!
//! Only [`QError::Unsupported`] counts as a refusal. Any other error of a
//! quantum solver — a numerical failure, cancellation, a memory refusal — is
//! returned rather than hidden behind the classical answer: falling back on a
//! failure would make a broken solver look like a working one.
//!
//! [`Verdict::from_crossover`] reads the classical comparison of
//! [`crate::crossover`] on the same model: when exact diagonalisation reaches
//! the target the verdict is classical. It never returns [`Route::Quantum`] —
//! that needs a resource estimate, which is made above this crate — so a
//! quantum verdict is constructed by the caller that holds one
//! ([`Verdict::quantum`]).
//!
//! # Plugging in a quantum solver
//!
//! A quantum impurity or active-space solver lives above this crate (the
//! quantum stack, `qemicore_sim`, `qemicore_stateprep`, `qemicore_estim`, sits
//! at layers 18–20 and this crate at 13). It implements [`Solver`]:
//!
//! - [`Solver::identity`] with [`SolverKind::QuantumSimulated`] (a
//!   statevector or shot simulation) or [`SolverKind::QuantumHardware`];
//! - [`Solver::admits`] refusing by name, as [`QError::Unsupported`], what it
//!   cannot do — more orbitals than its qubit budget, a Green's function, a
//!   finite temperature — so that the registry falls back before any work;
//! - [`Solver::solve`] filling [`Solution`] with what was asked: the energy
//!   from phase estimation or a variational state, a one-body density matrix
//!   and double occupancies from measured expectation values, and in
//!   [`Solution::errors`] its own terms (phase-estimation precision, shot
//!   noise, Trotter or ansatz error) with what each rests on;
//! - and leaving [`Solver::as_impurity`] at its default, so that a DMFT loop
//!   reaches it through [`AsImpurity`], which needs `one_rdm`,
//!   `double_occupancy` of orbital 0 and the Green's function on the grid.
//!   A solver that returns no Green's function is refused there by name.
//!
//! The workflow then builds the registry (`Registry::new(&ed)?.with(&quantum)`),
//! takes the verdict from the resource estimate against the classical row,
//! [selects](Registry::select) once per step — for a DMFT loop on the first
//! impurity of the loop, so that one solver serves every iteration — and
//! records the [`Choice`] in the result's provenance.
//!
//! # Temperature
//!
//! [`Temperature::Finite`] carries a physical inverse temperature, distinct
//! from the *fictitious* `β` of a [`Matsubara`] grid on which zero-temperature
//! functions are sampled. With a finite temperature a Matsubara grid must be
//! at that same `β` ([`Problem::validate`]). The exact-diagonalisation solver
//! implements it grand-canonically through [`crate::active_ed::thermal`], a
//! Lehmann sum over every state above a Boltzmann-weight cutoff; a
//! fixed-sector Green's function at finite temperature is refused by name.
//!
//! # What is not here
//!
//! - No quantum solver in this crate: the first one, a real-time quantum
//!   Krylov solver on the statevector simulator, is
//!   `qemicore_estim::krylov_solver`, which sits above this crate.
//! - No matrix-valued (multi-orbital) hybridisation: [`ImpuritySolver`] is
//!   single-orbital, as both DMFT loops are.
//! - No two-body density matrix beyond the on-site double occupancy, and no
//!   spin-resolved one-body density matrix.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;

use crate::active_ed::{MAX_ORBITALS, invalid, reciprocal};
use crate::crossover::{Crossover, Method};
use crate::model::ErrorTerm;

/// What a solver is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// A classical method exact for the problem it is given, up to its stated
    /// residual (exact diagonalisation).
    ClassicalExact,
    /// A classical approximation (DMRG at a finite bond dimension, quantum
    /// Monte Carlo, a truncated bath).
    ClassicalApproximate,
    /// A quantum algorithm run on a classical simulation of the device.
    QuantumSimulated,
    /// A quantum algorithm run on quantum hardware.
    QuantumHardware,
}

impl SolverKind {
    /// Whether the solver is a quantum algorithm.
    #[must_use]
    pub fn is_quantum(self) -> bool {
        matches!(self, Self::QuantumSimulated | Self::QuantumHardware)
    }

    /// The tag used in provenance.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::ClassicalExact => "classical_exact",
            Self::ClassicalApproximate => "classical_approximate",
            Self::QuantumSimulated => "quantum_simulated",
            Self::QuantumHardware => "quantum_hardware",
        }
    }
}

/// Who solved a problem, for provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Identity {
    /// The solver's name, as results and messages give it.
    pub name: &'static str,
    /// The module that implements it.
    pub module: &'static str,
    /// What it is.
    pub kind: SolverKind,
}

impl Identity {
    /// `name (module, kind)`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{} ({}, {})", self.name, self.module, self.kind.tag())
    }
}

/// Which particle numbers are searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Particles {
    /// One sector of fixed `(N↑, N↓)`.
    Sector(Sector),
    /// Every particle number: the Hamiltonian is the grand Hamiltonian
    /// `H − μN`, every level measured from the chemical potential, and its
    /// lowest state over all sectors is the ground state.
    GrandCanonical,
}

/// The temperature of a problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Temperature {
    /// The ground state.
    Zero,
    /// A physical inverse temperature `β`, in the inverse of the
    /// Hamiltonian's energy unit.
    Finite {
        /// `β > 0`.
        beta: f64,
    },
}

/// A Matsubara grid `ω_n = (2n + 1)π/β`, `n = 0 … count − 1`. At zero
/// temperature `β` is fictitious: it only sets the spacing on which
/// zero-temperature functions are sampled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matsubara {
    /// The inverse temperature `β` of the grid.
    pub beta: f64,
    /// Number of positive frequencies, from `π/β`.
    pub count: usize,
}

impl Matsubara {
    /// `ω_n = (2n + 1)π/β`.
    #[must_use]
    pub fn frequency(&self, n: usize) -> f64 {
        (2 * n + 1) as f64 * std::f64::consts::PI / self.beta
    }

    /// Refuse a grid without points or with a `β` that is not positive and
    /// finite.
    ///
    /// # Errors
    /// [`QError::InvalidInput`].
    pub fn validate(&self) -> Result<()> {
        if !(self.beta.is_finite() && self.beta > 0.0) || self.count == 0 {
            return Err(invalid(
                "embed.impurity.grid",
                format!(
                    "a Matsubara grid needs a positive finite beta and at least one frequency; \
                     got beta = {:e} and {} frequencies",
                    self.beta, self.count
                ),
            ));
        }
        Ok(())
    }
}

/// Where a Green's function is wanted.
#[derive(Debug, Clone, PartialEq)]
pub enum Axis {
    /// On a Matsubara grid, at `z = iω_n`.
    Matsubara(Matsubara),
    /// On the real axis at `z = ω + iη`.
    Real {
        /// The frequencies `ω`.
        frequencies: Vec<f64>,
        /// The broadening `η > 0`.
        broadening: f64,
    },
}

impl Axis {
    /// The complex frequencies `z`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an empty or non-finite axis or a
    /// broadening that is not positive.
    pub fn points(&self) -> Result<Vec<Complex>> {
        match self {
            Self::Matsubara(grid) => {
                grid.validate()?;
                Ok((0..grid.count)
                    .map(|n| Complex::new(0.0, grid.frequency(n)))
                    .collect())
            }
            Self::Real {
                frequencies,
                broadening,
            } => {
                if frequencies.is_empty()
                    || frequencies.iter().any(|w| !w.is_finite())
                    || !(broadening.is_finite() && *broadening > 0.0)
                {
                    return Err(invalid(
                        "wannier.solver.axis",
                        "a real axis needs at least one finite frequency and a positive finite \
                         broadening"
                            .into(),
                    ));
                }
                Ok(frequencies
                    .iter()
                    .map(|&w| Complex::new(w, *broadening))
                    .collect())
            }
        }
    }
}

/// A Green's function wanted.
#[derive(Debug, Clone, PartialEq)]
pub struct GreenRequest {
    /// The orbital `p`: `G_pp`, averaged over spin.
    pub orbital: usize,
    /// Where.
    pub axis: Axis,
}

/// What a solve is asked to return beyond the ground-state energy.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// Lowest states wanted, at least one (the ground state).
    pub states: usize,
    /// The spin-summed one-body density matrix of the ground state.
    pub one_rdm: bool,
    /// Orbitals whose double occupancy `⟨n_p↑ n_p↓⟩` is wanted.
    pub double_occupancy: Vec<usize>,
    /// A Green's function.
    pub green: Option<GreenRequest>,
}

impl Request {
    /// The ground-state energy and nothing else.
    #[must_use]
    pub fn energy() -> Self {
        Self {
            states: 1,
            one_rdm: false,
            double_occupancy: Vec::new(),
            green: None,
        }
    }
}

/// A problem for a solver.
#[derive(Debug, Clone)]
pub struct Problem {
    /// One-body `h_pq` and two-body `(pq|rs)` integrals over the active or
    /// impurity orbitals, in chemists' notation, with a constant. Energies
    /// returned exclude [`ActiveHamiltonian::core_energy`]: add it for the
    /// total.
    pub hamiltonian: ActiveHamiltonian,
    /// Which particle numbers.
    pub particles: Particles,
    /// The temperature.
    pub temperature: Temperature,
    /// What is wanted.
    pub request: Request,
}

impl Problem {
    /// Orbitals of the Hamiltonian.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.hamiltonian.one_body.rows()
    }

    /// The Anderson impurity on `grid` as a general problem: the grand
    /// Hamiltonian at zero temperature, with the one-body density matrix,
    /// the impurity's double occupancy and its Green's function asked for.
    #[must_use]
    pub fn impurity(model: &ImpurityModel, grid: Matsubara) -> Self {
        Self {
            hamiltonian: model.hamiltonian(),
            particles: Particles::GrandCanonical,
            temperature: Temperature::Zero,
            request: Request {
                states: 1,
                one_rdm: true,
                double_occupancy: vec![0],
                green: Some(GreenRequest {
                    orbital: 0,
                    axis: Axis::Matsubara(grid),
                }),
            },
        }
    }

    /// Refuse a malformed problem: integrals of the wrong shape or not
    /// finite, a sector that does not fit, a request for no state or for an
    /// orbital that does not exist, a malformed axis or temperature, and a
    /// Matsubara grid at a `β` other than a finite temperature's.
    ///
    /// # Errors
    /// [`QError::InvalidInput`].
    pub fn validate(&self) -> Result<()> {
        let h = &self.hamiltonian;
        let n = self.orbitals();
        let field = "wannier.solver.problem";
        if n == 0
            || h.one_body.cols() != n
            || h.two_body.len() != n.pow(4)
            || !h.core_energy.is_finite()
            || (0..n).any(|p| (0..n).any(|q| !h.one_body.get(p, q).is_finite()))
            || h.two_body.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                field,
                format!(
                    "the Hamiltonian needs a finite square one-body matrix over at least one \
                     orbital and n^4 finite two-body integrals; got {}x{} and {}",
                    n,
                    h.one_body.cols(),
                    h.two_body.len()
                ),
            ));
        }
        if let Particles::Sector(sector) = self.particles
            && (sector.alpha > n || sector.beta > n)
        {
            return Err(invalid(
                field,
                format!(
                    "{} up and {} down electrons do not fit {n} orbitals",
                    sector.alpha, sector.beta
                ),
            ));
        }
        let request = &self.request;
        let green_orbital = request.green.as_ref().map(|g| g.orbital);
        if request.states == 0
            || request
                .double_occupancy
                .iter()
                .chain(&green_orbital)
                .any(|&p| p >= n)
        {
            return Err(invalid(
                field,
                format!(
                    "at least one state, and orbitals below {n} for the double occupancy and \
                     the Green's function"
                ),
            ));
        }
        if let Some(green) = &request.green {
            green.axis.points()?;
        }
        if let Temperature::Finite { beta } = self.temperature {
            if !(beta.is_finite() && beta > 0.0) {
                return Err(invalid(
                    field,
                    format!("a finite temperature needs a positive finite beta, got {beta:e}"),
                ));
            }
            if let Some(GreenRequest {
                axis: Axis::Matsubara(grid),
                ..
            }) = &request.green
                && (grid.beta - beta).abs() > 1e-12 * beta
            {
                return Err(invalid(
                    field,
                    format!(
                        "at a finite temperature the Matsubara grid must be at that beta: the \
                         grid is at {} and the temperature at {beta}",
                        grid.beta
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// One eigenstate returned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Eigenvalue of the one- and two-body terms (without the constant).
    pub energy: f64,
    /// The sector it lies in.
    pub sector: Sector,
    /// `⟨S²⟩`.
    pub spin_squared: f64,
}

/// A Green's function returned.
#[derive(Debug, Clone, PartialEq)]
pub struct Green {
    /// The orbital.
    pub orbital: usize,
    /// The complex frequencies `z` it is evaluated at.
    pub points: Vec<Complex>,
    /// `G_pp(z)`, averaged over spin and the ground manifold.
    pub values: Vec<Complex>,
    /// Whether it is the exact Lehmann sum of the solver's states (every
    /// continued fraction ended by breakdown, for exact diagonalisation).
    pub exact: bool,
    /// Levels of the longest continued fraction; zero for a solver that has
    /// none.
    pub levels: usize,
    /// Largest `|⟨d d†⟩ + ⟨d† d⟩ − 1|` over the spins computed: the zeroth
    /// moment of the spectral function, which is one.
    pub norm_defect: f64,
}

/// What a solver returns.
#[derive(Debug, Clone)]
pub struct Solution {
    /// Who solved it.
    pub solver: Identity,
    /// The ground-state energy of the one- and two-body terms (without the
    /// constant).
    pub energy: f64,
    /// The lowest states, ascending; the first is the ground state.
    pub states: Vec<State>,
    /// The ground sector, and every sector found degenerate with it.
    pub sectors: Vec<Sector>,
    /// States in the ground manifold, each spin multiplet counted with its
    /// `2S + 1` members.
    pub degeneracy: usize,
    /// The spin-summed `γ_pq = Σ_σ ⟨a†_pσ a_qσ⟩`, averaged over the ground
    /// manifold, when asked for.
    pub one_rdm: Option<Matrix<f64>>,
    /// `⟨n_p↑ n_p↓⟩` of each orbital asked for, in the order asked.
    pub double_occupancy: Vec<f64>,
    /// The Green's function, when asked for.
    pub green: Option<Green>,
    /// Determinants (or the solver's equivalent) of the largest space worked
    /// in.
    pub largest_sector: usize,
    /// The solver's own error terms.
    pub errors: Vec<ErrorTerm>,
}

/// An active-space or impurity Hamiltonian solved for its ground state and
/// what else is requested.
pub trait Solver: Sync {
    /// Who this is.
    fn identity(&self) -> Identity;

    /// Whether this solver takes `problem`, decided before any work. The
    /// default admits everything and leaves the refusal to [`Solver::solve`].
    ///
    /// # Errors
    /// [`QError::Unsupported`] naming what is not supported — the refusal a
    /// [`Registry`] falls back on; [`QError::InvalidInput`] for a malformed
    /// problem.
    fn admits(&self, problem: &Problem) -> Result<()> {
        let _ = problem;
        Ok(())
    }

    /// Solve `problem`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for what the solver does not do; whatever else
    /// it raises.
    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution>;

    /// The solver's own impurity route, when it has one that a DMFT loop
    /// should call directly; [`AsImpurity`] otherwise builds the impurity
    /// solution from [`Solver::solve`].
    fn as_impurity(&self) -> Option<&dyn ImpuritySolver> {
        None
    }
}

/// An Anderson impurity with a discrete bath; levels from the chemical
/// potential.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpurityModel {
    /// The impurity level `ε_d`.
    pub level: f64,
    /// The impurity repulsion `U`.
    pub interaction: f64,
    /// The bath levels `ε_l`.
    pub bath_levels: Vec<f64>,
    /// The couplings `V_l`, one per bath level.
    pub bath_couplings: Vec<f64>,
}

impl ImpurityModel {
    /// Orbitals: the impurity and the bath.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        1 + self.bath_levels.len()
    }

    /// Refuse a model whose lists disagree, that is not finite, or that is
    /// above the exact-diagonalisation orbital ceiling.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] and [`QError::Unsupported`] accordingly.
    pub fn validate(&self) -> Result<()> {
        if self.bath_levels.len() != self.bath_couplings.len()
            || !self.level.is_finite()
            || !self.interaction.is_finite()
            || self
                .bath_levels
                .iter()
                .chain(&self.bath_couplings)
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "embed.impurity.model",
                "the bath needs one finite coupling per finite level, and a finite impurity \
                 level and repulsion"
                    .into(),
            ));
        }
        if self.orbitals() > MAX_ORBITALS {
            return Err(QError::Unsupported {
                what: format!(
                    "an impurity model of {} orbitals; the exact-diagonalisation ceiling is \
                     {MAX_ORBITALS}",
                    self.orbitals()
                ),
                hint: Some("use a smaller bath".into()),
            });
        }
        Ok(())
    }

    /// The model as a second-quantised Hamiltonian over its orbitals: the
    /// impurity is orbital 0, bath orbital `l` is orbital `1 + l`, and the
    /// one two-electron integral is `(00|00) = U`.
    #[must_use]
    pub fn hamiltonian(&self) -> ActiveHamiltonian {
        let n = self.orbitals();
        let mut one_body = Matrix::zeros(n, n);
        one_body.set(0, 0, self.level);
        for (l, (level, coupling)) in self
            .bath_levels
            .iter()
            .zip(&self.bath_couplings)
            .enumerate()
        {
            one_body.set(1 + l, 1 + l, *level);
            one_body.set(0, 1 + l, *coupling);
            one_body.set(1 + l, 0, *coupling);
        }
        let mut two_body = vec![0.0; n * n * n * n];
        two_body[0] = self.interaction;
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        }
    }

    /// `Δ(z) = Σ_l V_l² / (z − ε_l)`.
    #[must_use]
    pub fn hybridisation(&self, z: Complex) -> Complex {
        let mut acc = Complex::ZERO;
        for (level, coupling) in self.bath_levels.iter().zip(&self.bath_couplings) {
            acc += reciprocal(z - Complex::real(*level)).scale(coupling * coupling);
        }
        acc
    }
}

/// What an impurity solver returns.
#[derive(Debug, Clone)]
pub struct ImpuritySolution {
    /// The spin-averaged impurity Green's function `G(iω_n)`.
    pub green: Vec<Complex>,
    /// `Σ(iω_n) = iω_n − ε_d − Δ(iω_n) − 1/G(iω_n)`.
    pub self_energy: Vec<Complex>,
    /// Ground-state energy of the grand Hamiltonian.
    pub ground_energy: f64,
    /// The ground sector, and every sector found degenerate with it.
    pub sectors: Vec<Sector>,
    /// States in the ground manifold, each spin multiplet counted with its
    /// `2S + 1` members.
    pub degeneracy: usize,
    /// `⟨n_d↑ + n_d↓⟩`.
    pub occupation: f64,
    /// `⟨n_d↑ n_d↓⟩`.
    pub double_occupancy: f64,
    /// `⟨Σ_lσ V_l (d†_σ c_lσ + c†_lσ d_σ)⟩`.
    pub hybridisation_energy: f64,
    /// Determinants in the largest sector diagonalised.
    pub largest_sector: usize,
    /// Levels of the longest continued fraction.
    pub chain_steps: usize,
    /// Whether every continued fraction ended by breakdown, and so is the
    /// exact Lehmann sum of its sector.
    pub chains_exhausted: bool,
    /// Largest `|⟨d d†⟩ + ⟨d† d⟩ − 1|` over the spins computed: the zeroth
    /// moment of the spectral function, which is one.
    pub norm_defect: f64,
    /// Applications of a sector Hamiltonian to a vector.
    pub matvecs: u64,
    /// Lanczos runs, ground-state searches and continued fractions together.
    pub lanczos_runs: u64,
    /// The solver that produced this.
    pub solver: &'static str,
}

/// An impurity problem solved for its Matsubara Green's function.
///
/// The seam both DMFT loops call and nothing else, so a solver that returns
/// the same function on the same grid replaces the classical one without the
/// loops changing. [`crate::active_ed::ExactDiagonalisation`] is the
/// classical default; [`AsImpurity`] serves any [`Solver`] through it.
pub trait ImpuritySolver: Sync {
    /// The solver's name, for results and messages.
    fn name(&self) -> &'static str;

    /// Solve `model` on `grid`.
    ///
    /// # Errors
    /// Whatever the solver refuses.
    fn solve(&self, ctx: &Ctx, model: &ImpurityModel, grid: Matsubara) -> Result<ImpuritySolution>;
}

/// Any [`Solver`] as an [`ImpuritySolver`]: its own impurity route when it
/// has one ([`Solver::as_impurity`]), and otherwise the general solve of
/// [`Problem::impurity`], from which the occupation is `γ_00`, the
/// hybridisation energy `Σ_l V_l (γ_0l + γ_l0)`, and the self-energy Dyson's
/// equation with the discrete bath, as for exact diagonalisation.
#[derive(Clone, Copy)]
pub struct AsImpurity<'a>(pub &'a dyn Solver);

impl ImpuritySolver for AsImpurity<'_> {
    fn name(&self) -> &'static str {
        self.0.identity().name
    }

    fn solve(&self, ctx: &Ctx, model: &ImpurityModel, grid: Matsubara) -> Result<ImpuritySolution> {
        if let Some(native) = self.0.as_impurity() {
            return native.solve(ctx, model, grid);
        }
        model.validate()?;
        grid.validate()?;
        let problem = Problem::impurity(model, grid);
        let solution = self.0.solve(ctx, &problem)?;
        let name = self.0.identity().name;
        let missing = |what: &str| QError::Unsupported {
            what: format!("{name} as an impurity solver: it returned no {what}"),
            hint: Some(
                "a DMFT loop needs the Green's function on the grid, the one-body density \
                 matrix and the impurity's double occupancy"
                    .into(),
            ),
        };
        let green = solution
            .green
            .as_ref()
            .ok_or_else(|| missing("Green's function"))?;
        let gamma = solution
            .one_rdm
            .as_ref()
            .ok_or_else(|| missing("one-body density matrix"))?;
        let double_occupancy = *solution
            .double_occupancy
            .first()
            .ok_or_else(|| missing("double occupancy"))?;
        let n = model.orbitals();
        if green.values.len() != grid.count || gamma.rows() != n || gamma.cols() != n {
            return Err(QError::Numeric {
                operation: "wannier/solver".into(),
                message: format!(
                    "{name} returned {} Green's function values on a grid of {} and a density \
                     matrix of {}x{} for {n} orbitals",
                    green.values.len(),
                    grid.count,
                    gamma.rows(),
                    gamma.cols()
                ),
            });
        }
        let mut hybridisation_energy = 0.0;
        for (l, coupling) in model.bath_couplings.iter().enumerate() {
            hybridisation_energy += coupling * (gamma.get(0, 1 + l) + gamma.get(1 + l, 0));
        }
        let mut self_energy = Vec::with_capacity(grid.count);
        for (slot, value) in green.values.iter().enumerate() {
            let z = Complex::new(0.0, grid.frequency(slot));
            if !(value.re.is_finite() && value.im.is_finite()) || value.norm_sqr() == 0.0 {
                return Err(QError::Numeric {
                    operation: "wannier/solver".into(),
                    message: format!("{name}: the impurity Green's function is zero or not finite"),
                });
            }
            self_energy
                .push(z - Complex::real(model.level) - model.hybridisation(z) - reciprocal(*value));
        }
        Ok(ImpuritySolution {
            green: green.values.clone(),
            self_energy,
            ground_energy: solution.energy,
            sectors: solution.sectors.clone(),
            degeneracy: solution.degeneracy,
            occupation: gamma.get(0, 0),
            double_occupancy,
            hybridisation_energy,
            largest_sector: solution.largest_sector,
            chain_steps: green.levels,
            chains_exhausted: green.exact,
            norm_defect: green.norm_defect,
            matvecs: 0,
            lanczos_runs: 0,
            solver: name,
        })
    }
}

/// Which route a verdict favours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The classical solver answers the step to the target.
    Classical,
    /// A resource estimate says the quantum route improves the step.
    Quantum,
    /// Nothing decides: the classical default runs.
    Undetermined,
}

/// The crossover verdict for one solver step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The route favoured.
    pub route: Route,
    /// Why, in words a reader can check.
    pub reason: String,
}

impl Verdict {
    /// A classical verdict.
    #[must_use]
    pub fn classical(reason: impl Into<String>) -> Self {
        Self {
            route: Route::Classical,
            reason: reason.into(),
        }
    }

    /// A quantum verdict, from a resource estimate held by the caller.
    #[must_use]
    pub fn quantum(reason: impl Into<String>) -> Self {
        Self {
            route: Route::Quantum,
            reason: reason.into(),
        }
    }

    /// No verdict.
    #[must_use]
    pub fn undetermined(reason: impl Into<String>) -> Self {
        Self {
            route: Route::Undetermined,
            reason: reason.into(),
        }
    }

    /// The verdict the classical comparison on the same model supports, for
    /// an energy target per site in the model's unit: classical when exact
    /// diagonalisation ran and its residual per site is within the target,
    /// undetermined otherwise — the remaining classical rows are
    /// approximations, and whether a quantum solver improves on them needs a
    /// resource estimate this crate does not make. Never quantum.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a target that is not positive and finite.
    pub fn from_crossover(crossover: &Crossover, target_per_site: f64) -> Result<Self> {
        if !(target_per_site.is_finite() && target_per_site > 0.0) {
            return Err(invalid(
                "wannier.solver.target",
                format!("the energy target must be positive and finite, got {target_per_site:e}"),
            ));
        }
        let sites = crossover.cluster.sites;
        let exact = crossover
            .rows
            .iter()
            .find(|row| row.method == Method::ExactDiagonalisation);
        Ok(match exact.and_then(|row| row.energy_error) {
            Some(residual) if residual <= target_per_site => Self::classical(format!(
                "exact diagonalisation solves the {sites}-site model with a residual of \
                 {residual:.2e} per site, within the target of {target_per_site:.2e}: no other \
                 solver can improve the step"
            )),
            Some(residual) => Self::undetermined(format!(
                "exact diagonalisation of the {sites}-site model leaves a residual of \
                 {residual:.2e} per site, above the target of {target_per_site:.2e}; no resource \
                 estimate was compared"
            )),
            None => {
                let why = crossover
                    .omitted
                    .iter()
                    .find(|o| o.method == Method::ExactDiagonalisation)
                    .map_or("it did not run", |o| o.reason.as_str());
                Self::undetermined(format!(
                    "exact diagonalisation of the {sites}-site model is out of reach ({why}); the \
                     classical rows left are approximations, and whether a quantum solver \
                     improves on them needs a resource estimate"
                ))
            }
        })
    }
}

/// A solver passed over, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declined {
    /// The solver.
    pub solver: Identity,
    /// Its refusal.
    pub reason: String,
}

/// The record of one selection, for the caller's provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// The verdict the selection followed.
    pub verdict: Verdict,
    /// The solver chosen.
    pub chosen: Identity,
    /// Every solver tried and refused, in order.
    pub declined: Vec<Declined>,
    /// Whether the verdict favoured the quantum route and the classical
    /// default ran instead.
    pub fallback: bool,
}

impl Choice {
    /// One line for a log or a report.
    #[must_use]
    pub fn summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!(
            "{} chosen ({:?} verdict: {})",
            self.chosen.label(),
            self.verdict.route,
            self.verdict.reason
        );
        for declined in &self.declined {
            let _ = write!(
                out,
                "; {} declined: {}",
                declined.solver.name, declined.reason
            );
        }
        if self.fallback {
            out.push_str("; fell back to the classical default");
        }
        out
    }
}

/// A selected solver and the record of its selection.
#[derive(Clone)]
pub struct Selection<'a> {
    /// The solver to run.
    pub solver: &'a dyn Solver,
    /// Why it was chosen.
    pub choice: Choice,
}

/// The solvers one step may use: a classical default and alternatives in
/// order of preference.
#[derive(Clone)]
pub struct Registry<'a> {
    classical: &'a dyn Solver,
    alternatives: Vec<&'a dyn Solver>,
}

fn refusal(error: &QError) -> Option<String> {
    match error {
        QError::Unsupported { what, hint } => Some(match hint {
            Some(hint) => format!("{what} ({hint})"),
            None => what.clone(),
        }),
        _ => None,
    }
}

impl<'a> Registry<'a> {
    /// A registry with `classical` as its default.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a quantum solver as the default: the
    /// default is what runs when the quantum route is not taken.
    pub fn new(classical: &'a dyn Solver) -> Result<Self> {
        let identity = classical.identity();
        if identity.kind.is_quantum() {
            return Err(invalid(
                "wannier.solver.registry",
                format!(
                    "{} is a quantum solver and cannot be the classical default",
                    identity.label()
                ),
            ));
        }
        Ok(Self {
            classical,
            alternatives: Vec::new(),
        })
    }

    /// Add an alternative after those already held.
    #[must_use]
    pub fn with(mut self, solver: &'a dyn Solver) -> Self {
        self.alternatives.push(solver);
        self
    }

    /// The classical default.
    #[must_use]
    pub fn classical(&self) -> &'a dyn Solver {
        self.classical
    }

    /// Choose a solver for `problem` under `verdict`, without solving: the
    /// classical default unless the verdict is quantum, and then the first
    /// quantum alternative that admits the problem.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a malformed problem; any error of an
    /// alternative's [`Solver::admits`] other than a refusal.
    pub fn select(&self, verdict: &Verdict, problem: &Problem) -> Result<Selection<'a>> {
        let (quantum, choice) = self.pick(verdict, problem)?;
        Ok(Selection {
            solver: quantum.unwrap_or(self.classical),
            choice,
        })
    }

    /// The quantum alternative chosen, if any, and the record.
    fn pick(
        &self,
        verdict: &Verdict,
        problem: &Problem,
    ) -> Result<(Option<&'a dyn Solver>, Choice)> {
        problem.validate()?;
        let mut declined = Vec::new();
        if verdict.route == Route::Quantum {
            for &solver in &self.alternatives {
                let identity = solver.identity();
                if !identity.kind.is_quantum() {
                    continue;
                }
                match solver.admits(problem) {
                    Ok(()) => {
                        let choice = Choice {
                            verdict: verdict.clone(),
                            chosen: identity,
                            declined,
                            fallback: false,
                        };
                        return Ok((Some(solver), choice));
                    }
                    Err(error) => match refusal(&error) {
                        Some(reason) => declined.push(Declined {
                            solver: identity,
                            reason,
                        }),
                        None => return Err(error),
                    },
                }
            }
        }
        let choice = Choice {
            verdict: verdict.clone(),
            chosen: self.classical.identity(),
            declined,
            fallback: verdict.route == Route::Quantum,
        };
        Ok((None, choice))
    }

    /// Select and solve; a quantum solver that refuses during the solve is
    /// recorded and the classical default solves instead.
    ///
    /// # Errors
    /// As [`Registry::select`]; every error of the classical default; every
    /// error of a quantum solver other than a refusal.
    pub fn solve(
        &self,
        ctx: &Ctx,
        verdict: &Verdict,
        problem: &Problem,
    ) -> Result<(Solution, Choice)> {
        let (quantum, mut choice) = self.pick(verdict, problem)?;
        let Some(solver) = quantum else {
            return Ok((self.classical.solve(ctx, problem)?, choice));
        };
        match solver.solve(ctx, problem) {
            Ok(solution) => Ok((solution, choice)),
            Err(error) => {
                let Some(reason) = refusal(&error) else {
                    return Err(error);
                };
                choice.declined.push(Declined {
                    solver: choice.chosen,
                    reason,
                });
                choice.chosen = self.classical.identity();
                choice.fallback = true;
                Ok((self.classical.solve(ctx, problem)?, choice))
            }
        }
    }
}
