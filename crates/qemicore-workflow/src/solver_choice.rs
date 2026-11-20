//! The solver registry of `qemicore_wannier::solver` at the steps the
//! workflow hands an impurity or an active space to: the `task.prop =
//! "dmft"` model job (zero and finite temperature), the `embed` verb's DMFT
//! loop and the plane-wave point-defect job (`task.prop = "qdet"`).
//!
//! Each step builds a [`Registry`] with the classical default — exact
//! diagonalisation, `qemicore_wannier::active_ed` or the embed crate's own —
//! and the quantum Krylov solver of `qemicore_estim::krylov_solver` after it,
//! selects once, on the first problem the loop hands its solver, so that one
//! solver serves every iteration, and records [`Choice::summary`] in the
//! result's provenance: `model.dmft.solver` of a model job,
//! `details.solver.selection` of the embed verb, `plane_wave.qdet.choices`
//! of a defect job.
//!
//! # The verdict
//!
//! The job names it (`qemicore_wannier::solver::Route`): `"auto"` — the default — is
//! [`Verdict::undetermined`] with [`VERDICT`]: no step here holds a
//! classical comparison against an energy target or a resource estimate for
//! its problem ([`Verdict::from_crossover`] needs a crossover on the same
//! model and is never quantum), so nothing favours the quantum route and the
//! classical default runs, to the bit as before the registry held a quantum
//! solver. `"classical"` is [`Verdict::classical`], `"quantum"`
//! [`Verdict::quantum`] — the job's own request, research, and said so in the
//! record. The quantum Krylov solver refuses by name a finite temperature
//! and a problem above its qubit budget ([`krylov_solver::DEFAULT_QUBITS`]);
//! the registry then falls back to the classical default and the record says
//! so ("fell back"). A refusal raised during the solve rather than at
//! admission falls back the same way.
//!
//! # What is not here
//!
//! - No resource estimate behind a quantum verdict: the quantum route is
//!   taken because the job asked for it, and the solver is a statevector
//!   simulation in exact-statevector mode (no shots), an instrument for
//!   checking the algorithm against exact diagonalisation on small problems.
//! - No crossover verdict for a DMFT or defect job: a `task.prop =
//!   "crossover"` job compares the classical solvers on a cluster but states
//!   no energy target, and these jobs run no crossover.
//!
//! Selecting through the registry changes no bit of either loop under the
//! default verdict: the default is reached through [`AsImpurity`], which
//! hands the solver's own impurity route over.

use std::sync::{Mutex, OnceLock};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_estim::krylov_solver::{self, QuantumKrylov};
use qemicore_wannier::solver::{
    AsImpurity, Choice, Declined, Identity, ImpurityModel, ImpuritySolution, ImpuritySolver,
    Matsubara, Problem, Registry, Selection, Solution, Solver, Verdict,
};

/// The verdict a step selects under when the job asks for nothing.
pub(crate) const VERDICT: &str = "no classical comparison against an energy target and no \
    resource estimate for the impurity was made at this step, so nothing favours a quantum \
    solver; the classical default runs";

/// The spellings of a job's solver request.
pub(crate) const ROUTES: [&str; 3] = ["auto", "classical", "quantum"];

/// The verdict a job's `solver` member names, for the field `field`.
///
/// # Errors
/// `INVALID_INPUT` for a spelling not in [`ROUTES`].
pub(crate) fn verdict(requested: Option<&str>, field: &str) -> Result<Verdict> {
    match requested.unwrap_or("auto") {
        "auto" => Ok(Verdict::undetermined(VERDICT)),
        "classical" => Ok(Verdict::classical(format!(
            "{field} = \"classical\": the job asked for the classical default"
        ))),
        "quantum" => Ok(Verdict::quantum(format!(
            "{field} = \"quantum\": the job asked for the quantum route (research; a \
             statevector simulation in exact-statevector mode, no resource estimate compared)"
        ))),
        other => Err(QError::InvalidInput {
            field: field.into(),
            message: format!(
                "{other:?} is not a solver route; give one of {}",
                ROUTES.join(", ")
            ),
        }),
    }
}

/// The quantum alternative every registry here holds: the quantum Krylov
/// solver at its default settings (exact evolution oracle,
/// [`krylov_solver::DEFAULT_QUBITS`] qubits).
pub(crate) fn quantum() -> &'static QuantumKrylov {
    static QUANTUM: OnceLock<QuantumKrylov> = OnceLock::new();
    QUANTUM.get_or_init(QuantumKrylov::default)
}

/// A registry of `classical` with the quantum Krylov solver after it.
///
/// # Errors
/// As [`Registry::new`].
pub(crate) fn registry(classical: &dyn Solver) -> Result<Registry<'_>> {
    Ok(Registry::new(classical)?.with(quantum()))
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

/// A solver that selects from a registry on its first call and serves every
/// later call with that selection; an impurity solver of a DMFT loop and, for
/// the finite-temperature loop, a [`Solver`].
pub(crate) struct Selected<'a> {
    registry: Registry<'a>,
    verdict: Verdict,
    chosen: Mutex<Option<Selection<'a>>>,
}

impl<'a> Selected<'a> {
    /// A registry with `classical` as its default and the quantum Krylov
    /// solver after it, selecting under the undetermined [`VERDICT`].
    ///
    /// # Errors
    /// As [`Registry::new`].
    pub(crate) fn new(classical: &'a dyn Solver) -> Result<Self> {
        Self::with_verdict(classical, Verdict::undetermined(VERDICT))
    }

    /// As [`Self::new`], selecting under `verdict`.
    ///
    /// # Errors
    /// As [`Registry::new`].
    pub(crate) fn with_verdict(classical: &'a dyn Solver, verdict: Verdict) -> Result<Self> {
        Ok(Self {
            registry: registry(classical)?,
            verdict,
            chosen: Mutex::new(None),
        })
    }

    fn poisoned() -> QError {
        QError::Internal {
            location: "workflow/solver_choice".into(),
            message: "the selection was poisoned by a panic".into(),
        }
    }

    /// The record of the selection, once one was made.
    pub(crate) fn choice(&self) -> Option<Choice> {
        self.chosen
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|s| s.choice.clone()))
    }

    /// One line for the result's provenance, once a selection was made.
    pub(crate) fn summary(&self) -> Option<String> {
        self.choice().as_ref().map(Choice::summary)
    }

    /// The solver selected for `problem` (selecting on the first call).
    fn selection(&self, problem: &Problem) -> Result<&'a dyn Solver> {
        let mut slot = self.chosen.lock().map_err(|_| Self::poisoned())?;
        if let Some(selection) = slot.as_ref() {
            return Ok(selection.solver);
        }
        let selection = self.registry.select(&self.verdict, problem)?;
        let solver = selection.solver;
        *slot = Some(selection);
        Ok(solver)
    }

    /// Run `work` on the selected solver; a quantum solver that refuses
    /// during the run is recorded and replaced by the classical default for
    /// this and every later call.
    fn run<T>(&self, problem: &Problem, work: impl Fn(&dyn Solver) -> Result<T>) -> Result<T> {
        let solver = self.selection(problem)?;
        match work(solver) {
            Err(error) if solver.identity().kind.is_quantum() => {
                let Some(reason) = refusal(&error) else {
                    return Err(error);
                };
                let classical = self.registry.classical();
                {
                    let mut slot = self.chosen.lock().map_err(|_| Self::poisoned())?;
                    if let Some(selection) = slot.as_mut() {
                        selection.choice.declined.push(Declined {
                            solver: solver.identity(),
                            reason,
                        });
                        selection.choice.chosen = classical.identity();
                        selection.choice.fallback = true;
                        selection.solver = classical;
                    }
                }
                work(classical)
            }
            outcome => outcome,
        }
    }
}

impl ImpuritySolver for Selected<'_> {
    fn name(&self) -> &'static str {
        self.chosen
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|s| s.solver.identity().name))
            .unwrap_or_else(|| self.registry.classical().identity().name)
    }

    fn solve(&self, ctx: &Ctx, model: &ImpurityModel, grid: Matsubara) -> Result<ImpuritySolution> {
        let problem = Problem::impurity(model, grid);
        self.run(&problem, |solver| {
            AsImpurity(solver).solve(ctx, model, grid)
        })
    }
}

impl Solver for Selected<'_> {
    fn identity(&self) -> Identity {
        self.chosen
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|s| s.solver.identity()))
            .unwrap_or_else(|| self.registry.classical().identity())
    }

    fn admits(&self, problem: &Problem) -> Result<()> {
        let solver = self.selection(problem)?;
        solver.admits(problem)
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        self.run(problem, |solver| solver.solve(ctx, problem))
    }
}

/// What the capabilities document says of the selection.
pub(crate) fn capabilities() -> serde_json::Value {
    let settings = krylov_solver::Settings::default();
    serde_json::json!({
        "library": "qemicore_wannier::solver::{Registry, Verdict, Choice}",
        "steps": ["task.prop = \"dmft\" (model.dmft.solver; record model.dmft.solver)",
                  "the embed verb's dmft method (details.solver.selection; auto only)",
                  "task.prop = \"qdet\" (cell.qdet.solver; record plane_wave.qdet.choices)"],
        "routes": ROUTES,
        "classical_default": qemicore_wannier::active_ed::IDENTITY.label(),
        "quantum_alternatives": [{
            "solver": krylov_solver::IDENTITY.label(),
            "track": "research",
            "max_qubits": settings.max_qubits,
            "ceiling_qubits": krylov_solver::MAX_QUBITS,
            "evolution": "exact (the oracle); no shots",
            "refuses": "a finite temperature (thermal-state preparation is not implemented) and more spin orbitals than its qubit budget; the registry falls back to the classical default and records it"
        }],
        "verdict": {
            "auto": VERDICT,
            "classical": "the job's request",
            "quantum": "the job's request (research); no resource estimate is compared"
        },
        "selected": "once per step, on the first problem of the loop",
    })
}
