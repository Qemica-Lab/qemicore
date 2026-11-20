//! Real-time evolution of a qubit Hamiltonian — an electronic one in
//! practice — run, not only costed.
//!
//! [`ExactPropagator`] is the classical default: `e^{−iHt}ψ` by dense
//! diagonalisation (`qemicore_resource::trotter_check::exact_evolution`).
//! [`TrotterCircuit`] is the quantum solver: it takes the step count
//! of `qemicore_resource::dynamics` for the requested time, error and order,
//! has `qemicore_qir::trotter` emit the circuit with exactly that count, runs
//! it on the native statevector, and measures the error it actually reached
//! against the exact evolution (`qemicore_resource::trotter_check::run`). Its
//! solution carries that check, so every run says whether the bound held.
//!
//! The verdict is classical whenever the dense exact evolution fits — every
//! problem this solver can run, by construction — because simulating time
//! evolution is a theorem-level advantage only past the sizes a
//! classical machine can diagonalise.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliSum};
use qemicore_resource::dynamics::Settings;
use qemicore_resource::trotter_check::{self, Check};

use super::{Basis, ErrorTerm, Identity, Problem, Solver, SolverKind, Verdict, term, unquantified};

/// `e^{−iHt}ψ` to a target operator-norm error.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectronDynamicsProblem {
    /// A Hermitian qubit Hamiltonian with real coefficients.
    pub hamiltonian: PauliSum,
    /// The initial state, `2^n` amplitudes.
    pub initial: Vec<Complex>,
    /// Time, target error and product-formula order.
    pub settings: Settings,
}

impl Problem for ElectronDynamicsProblem {
    type Solution = ElectronDynamics;

    fn validate(&self) -> Result<()> {
        let norm: f64 = self.initial.iter().map(|z| z.norm_sqr()).sum();
        if self.initial.len() != 1 << self.hamiltonian.qubits() || (norm - 1.0).abs() > 1e-10 {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.electronic.initial".into(),
                message: format!(
                    "a normalised state of {} amplitudes",
                    1_usize << self.hamiltonian.qubits()
                ),
            });
        }
        Ok(())
    }
}

/// An evolved state.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectronDynamics {
    /// Who evolved it.
    pub solver: Identity,
    /// `ψ(t)`.
    pub state: Vec<Complex>,
    /// The bound checked by running; `None` classically.
    pub check: Option<Check>,
    /// The solver's own error terms.
    pub errors: Vec<ErrorTerm>,
}

/// Classical while the exact evolution fits a dense matrix.
#[must_use]
pub fn verdict(problem: &ElectronDynamicsProblem) -> Verdict {
    let qubits = problem.hamiltonian.qubits();
    if qubits <= trotter_check::MAX_QUBITS {
        Verdict::classical(format!(
            "{qubits} qubits diagonalise densely; exact evolution is the answer and a product \
             formula can only approximate it"
        ))
    } else {
        Verdict::undetermined(
            "past dense diagonalisation; the product-formula cost from \
             qemicore_resource::dynamics is the comparison to make"
                .to_owned(),
        )
    }
}

/// Dense diagonalisation: the classical default.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExactPropagator;

impl Solver<ElectronDynamicsProblem> for ExactPropagator {
    fn identity(&self) -> Identity {
        Identity {
            name: "exact_propagator",
            module: "qemicore_resource::trotter_check",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn admits(&self, problem: &ElectronDynamicsProblem) -> Result<()> {
        if problem.hamiltonian.qubits() > trotter_check::MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!(
                    "dense exact evolution on {} qubits",
                    problem.hamiltonian.qubits()
                ),
                hint: Some(format!("stops at {} qubits", trotter_check::MAX_QUBITS)),
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &ElectronDynamicsProblem) -> Result<ElectronDynamics> {
        problem.validate()?;
        self.admits(problem)?;
        let state = trotter_check::exact_evolution(
            ctx,
            &problem.hamiltonian,
            &problem.initial,
            problem.settings.time,
        )?;
        Ok(ElectronDynamics {
            solver: self.identity(),
            state,
            check: None,
            errors: vec![unquantified(
                "eigensolver",
                "state norm",
                "dense Jacobi diagonalisation, exact to its convergence threshold",
            )],
        })
    }
}

/// The bound's Trotter circuit on the statevector.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrotterCircuit;

impl Solver<ElectronDynamicsProblem> for TrotterCircuit {
    fn identity(&self) -> Identity {
        Identity {
            name: "trotter_circuit",
            module: "qemicore_resource::trotter_check",
            kind: SolverKind::QuantumSimulated,
        }
    }

    fn admits(&self, problem: &ElectronDynamicsProblem) -> Result<()> {
        if problem.hamiltonian.qubits() > trotter_check::MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!(
                    "a checked Trotter run on {} qubits",
                    problem.hamiltonian.qubits()
                ),
                hint: Some(
                    "the check needs the exact evolution; trotter_check::emission checks the \
                     step count without running"
                        .into(),
                ),
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &ElectronDynamicsProblem) -> Result<ElectronDynamics> {
        problem.validate()?;
        self.admits(problem)?;
        let check = trotter_check::run(
            ctx,
            &problem.hamiltonian,
            &problem.initial,
            problem.settings,
        )?;
        let mut errors = vec![
            term(
                "trotter_bound",
                check.target,
                "operator norm",
                Basis::Bound,
                format!(
                    "{} steps from the commutator bound (Childs et al. 2021)",
                    check.steps
                ),
            ),
            term(
                "trotter_measured",
                check.operator_error.unwrap_or(check.state_error),
                "operator norm",
                Basis::Measured,
                format!(
                    "the emitted circuit run against the exact evolution; {} the target",
                    if check.within_target {
                        "within"
                    } else {
                        "OUTSIDE"
                    }
                ),
            ),
        ];
        errors.push(unquantified(
            "synthesis_and_shots",
            "operator norm",
            "rotations are exact and amplitudes are read from the simulator; synthesis error \
             and shot noise are not included",
        ));
        Ok(ElectronDynamics {
            solver: self.identity(),
            state: check.state.clone(),
            check: Some(check),
            errors,
        })
    }
}
