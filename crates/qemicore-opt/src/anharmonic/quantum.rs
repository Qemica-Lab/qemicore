//! Quantum solvers for vibrations and dynamics, each behind a solver seam
//! with a classical default.
//!
//! # Four problems, two solvers each
//!
//! | Problem | Classical default | Quantum solver (simulated) |
//! |---|---|---|
//! | [`vibrational::VibrationalProblem`]: anharmonic fundamentals of a Watson Hamiltonian | [`vibrational::Vci`] — VCI in the full truncated space | [`vibrational::BosonicSimulation`] — the encoded Hamiltonian's Trotter circuit on the statevector, energies read from a time series |
//! | [`vibronic::VibronicProblem`]: a Franck–Condon profile from the Duschinsky relation | [`vibronic::ExactFranckCondon`] — the Sharp–Rosenstock recursion of [`super::duschinsky`] | [`vibronic::BosonSampling`] — the Gaussian boson sampler of Huh *et al.* (2015), simulated exactly and sampled |
//! | [`nuclear::WavepacketProblem`]: a nuclear wavepacket on one surface or two coupled ones | [`nuclear::SplitOperator`] — FFT split-operator | [`nuclear::GridCircuit`] — first-quantized grid circuit (Kassal *et al.* 2008; Ollitrault, Mazzola, Tavernelli 2020) on the statevector |
//! | [`electronic::ElectronDynamicsProblem`]: real-time evolution of a qubit Hamiltonian | [`electronic::ExactPropagator`] — dense diagonalisation | [`electronic::TrotterCircuit`] — the Trotter bound's step count, emitted and run |
//!
//! Every quantum solver here runs on a native simulation of its device — the
//! qubit solvers on the statevector simulator, the boson sampler through the
//! exact output amplitudes of its Gaussian state — and every one is compared in the tests with its classical default on the same
//! discretisation — the same truncated modal basis, the same Duschinsky
//! relation, the same grid and step, the same Hamiltonian. They are research
//! instruments: they show the algorithm runs and agrees, with its errors
//! named, on problems small enough to have an answer. **None is an advantage
//! claim**, and [`vibrational::verdict`] and its siblings say classical
//! whenever the classical solver holds the problem.
//!
//! # The seam
//!
//! `qemicore_wannier::solver::Solver` is the seam for fermionic active-space
//! and impurity problems: its [`Problem`](qemicore_wannier::solver::Problem)
//! is one- and two-body integrals with particle sectors. None of these four
//! problems has that shape, so this module has a sibling with the same
//! anatomy, generic over the problem: [`Solver::identity`] (reusing
//! [`Identity`] and [`SolverKind`]), [`Solver::admits`] refusing by name with
//! [`QError::Unsupported`] before any work, [`Solver::solve`], and a
//! [`Registry`] holding a classical default and quantum alternatives that
//! [selects](Registry::select) by a [`Verdict`] and records a [`Choice`] —
//! the same provenance types, so a workflow logs either seam's choice the
//! same way. Only [`QError::Unsupported`] is a refusal that falls back; any
//! other error of a quantum solver is returned.
//!
//! Every solution carries [`ErrorTerm`]s in the house shape: a name, a value
//! when one was obtained, its unit, what it rests on ([`Basis`]) and why.
//!
//! # What is not here
//!
//! - Hardware: every quantum solver is [`SolverKind::QuantumSimulated`].
//! - Shot noise on qubit hardware: the simulator hands over amplitudes, and
//!   each solution names the measurement it would need instead.
//! - Hot bands and Herzberg–Teller intensities in the vibronic profile; more
//!   than one nuclear coordinate in the wavepacket; a time-dependent field in
//!   the electron dynamics.

pub mod electronic;
pub mod nuclear;
pub mod vibrational;
pub mod vibronic;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
pub use qemicore_wannier::model::{Basis, ErrorTerm};
pub use qemicore_wannier::solver::{Choice, Declined, Identity, Route, SolverKind, Verdict};

/// A problem a [`Solver`] takes.
pub trait Problem {
    /// What a solve returns.
    type Solution;

    /// Refuse a malformed problem.
    ///
    /// # Errors
    /// [`QError::InvalidInput`].
    fn validate(&self) -> Result<()>;
}

/// One way of solving a [`Problem`]: the sibling of
/// `qemicore_wannier::solver::Solver` for problems that are not fermionic
/// active spaces.
pub trait Solver<P: Problem>: Sync {
    /// Who this is.
    fn identity(&self) -> Identity;

    /// Whether this solver takes `problem`, decided before any work.
    ///
    /// # Errors
    /// [`QError::Unsupported`] naming what is not supported — the refusal a
    /// [`Registry`] falls back on; [`QError::InvalidInput`] for a malformed
    /// problem.
    fn admits(&self, problem: &P) -> Result<()> {
        let _ = problem;
        Ok(())
    }

    /// Solve `problem`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for what the solver does not do; whatever else
    /// it raises.
    fn solve(&self, ctx: &Ctx, problem: &P) -> Result<P::Solution>;
}

/// A solution with the solver that produced it and how it was chosen.
#[derive(Debug, Clone)]
pub struct Outcome<S> {
    /// The solution.
    pub solution: S,
    /// The selection: verdict, solver chosen, refusals, fallback.
    pub choice: Choice,
}

/// A classical default and quantum alternatives for one problem type.
pub struct Registry<'a, P: Problem> {
    classical: &'a dyn Solver<P>,
    alternatives: Vec<&'a dyn Solver<P>>,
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

impl<'a, P: Problem> Registry<'a, P> {
    /// A registry with `classical` as the default.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the default is a quantum solver.
    pub fn new(classical: &'a dyn Solver<P>) -> Result<Self> {
        let identity = classical.identity();
        if identity.kind.is_quantum() {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.registry".into(),
                message: format!(
                    "{} is a quantum solver and cannot be the classical default",
                    identity.label()
                ),
            });
        }
        Ok(Self {
            classical,
            alternatives: Vec::new(),
        })
    }

    /// Add an alternative, tried in the order added.
    #[must_use]
    pub fn with(mut self, solver: &'a dyn Solver<P>) -> Self {
        self.alternatives.push(solver);
        self
    }

    /// The classical default.
    #[must_use]
    pub fn classical(&self) -> &'a dyn Solver<P> {
        self.classical
    }

    /// The solver `verdict` calls for: the default unless the route is
    /// quantum, and then the first quantum alternative that admits the
    /// problem, each refusal recorded.
    ///
    /// # Errors
    /// The problem's own refusal; a quantum solver's non-refusal error from
    /// [`Solver::admits`].
    pub fn select(&self, verdict: &Verdict, problem: &P) -> Result<(&'a dyn Solver<P>, Choice)> {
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
                        return Ok((
                            solver,
                            Choice {
                                verdict: verdict.clone(),
                                chosen: identity,
                                declined,
                                fallback: false,
                            },
                        ));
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
        let fallback = verdict.route == Route::Quantum;
        Ok((
            self.classical,
            Choice {
                verdict: verdict.clone(),
                chosen: self.classical.identity(),
                declined,
                fallback,
            },
        ))
    }

    /// Select and solve; a quantum solver that refuses during the solve is
    /// recorded and the classical default runs.
    ///
    /// # Errors
    /// As [`Self::select`]; any error of the solver run other than a refusal
    /// by a quantum one.
    pub fn solve(&self, ctx: &Ctx, verdict: &Verdict, problem: &P) -> Result<Outcome<P::Solution>> {
        let (solver, mut choice) = self.select(verdict, problem)?;
        match solver.solve(ctx, problem) {
            Ok(solution) => Ok(Outcome { solution, choice }),
            Err(error) if solver.identity().kind.is_quantum() => {
                let Some(reason) = refusal(&error) else {
                    return Err(error);
                };
                choice.declined.push(Declined {
                    solver: solver.identity(),
                    reason,
                });
                choice.chosen = self.classical.identity();
                choice.fallback = true;
                let solution = self.classical.solve(ctx, problem)?;
                Ok(Outcome { solution, choice })
            }
            Err(error) => Err(error),
        }
    }
}

/// Solve `problem` through `registry` as `verdict` directs.
///
/// # Errors
/// As [`Registry::solve`].
pub fn run<P: Problem>(
    ctx: &Ctx,
    registry: &Registry<'_, P>,
    verdict: &Verdict,
    problem: &P,
) -> Result<Outcome<P::Solution>> {
    registry.solve(ctx, verdict, problem)
}

/// An [`ErrorTerm`] with a number.
pub(crate) fn term(
    name: &'static str,
    value: f64,
    unit: &'static str,
    basis: Basis,
    detail: impl Into<String>,
) -> ErrorTerm {
    ErrorTerm {
        name,
        value: Some(value),
        unit,
        basis,
        detail: detail.into(),
    }
}

/// An [`ErrorTerm`] without a number, saying why.
pub(crate) fn unquantified(
    name: &'static str,
    unit: &'static str,
    detail: impl Into<String>,
) -> ErrorTerm {
    ErrorTerm {
        name,
        value: None,
        unit,
        basis: Basis::Heuristic,
        detail: detail.into(),
    }
}
