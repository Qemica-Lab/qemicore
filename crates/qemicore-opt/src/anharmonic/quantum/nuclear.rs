//! Nuclear wavepacket dynamics on `opt`'s surfaces: the classical
//! split-operator propagation and the first-quantized grid circuit run on the
//! statevector.
//!
//! # The problem
//!
//! A [`WavepacketProblem`] is a `qemicore_qir::nuclear::Propagation` — grid,
//! mass, one surface or two coupled diabatic surfaces, time step — with an
//! initial packet and a number of steps. [`potential_along_mode`] cuts one
//! mode of a quartic force field: in the dimensionless normal coordinate of
//! [`crate::anharmonic`] the kinetic energy is `(ω/2)p²`, so the mass is
//! `1/ω` in units where energies are cm⁻¹ and times are cm.
//!
//! # The two solvers, and why they agree
//!
//! [`SplitOperator`] applies the Strang split-operator step with FFTs
//! (Feit, Fleck and Steiger 1982). [`GridCircuit`] executes the same step as a
//! circuit — Walsh-decomposed diagonal phases and quantum Fourier transforms
//! (Kassal *et al.* 2008; the two-surface form after Ollitrault, Mazzola and
//! Tavernelli 2020) — on the native statevector. They are the same
//! discretised propagator, so they agree to rounding; the tests hold them to
//! `1e-10`. The quantum solver's content is that this propagator is a
//! polynomial-size circuit in the number of qubits for every step.
//!
//! # Errors both carry
//!
//! - **Splitting** (`Heuristic`): `‖ψ(δ) − ψ(δ/2)‖` from a classical rerun at
//!   half the step, which estimates the `O(δ²)` global error of the splitting.
//! - **Boundary** (`Measured`): the largest probability on the outer eighth of
//!   the grid at the end, where the periodic grid would wrap the packet.
//! - The quantum one also reports the Walsh angles it dropped (`Bound`).

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_qir::nuclear::{Grid, Propagation};
use qemicore_sim::statevector::{self, Statevector};

use super::{Basis, ErrorTerm, Identity, Problem, Solver, SolverKind, Verdict, term, unquantified};
use crate::anharmonic::force_field::QuarticForceField;

/// Widest register the statevector solver takes.
pub const MAX_SIMULATED_QUBITS: usize = 16;

/// Most grid points the classical solver is verdicted sufficient for.
pub const CLASSICAL_GRID_CEILING: usize = 1 << 20;

/// A wavepacket to propagate.
#[derive(Debug, Clone, PartialEq)]
pub struct WavepacketProblem {
    /// Grid, mass, surfaces, step.
    pub propagation: Propagation,
    /// The initial packet in the register's layout (index `j`, or `j + N·e`).
    pub initial: Vec<Complex>,
    /// Steps.
    pub steps: u32,
}

impl Problem for WavepacketProblem {
    type Solution = Wavepacket;

    fn validate(&self) -> Result<()> {
        let expected = 1_usize << self.propagation.qubits();
        let norm: f64 = self.initial.iter().map(|z| z.norm_sqr()).sum();
        if self.initial.len() != expected || (norm - 1.0).abs() > 1e-10 || self.steps == 0 {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.nuclear".into(),
                message: format!(
                    "a normalised packet of {expected} amplitudes and at least one step"
                ),
            });
        }
        Ok(())
    }
}

/// A propagated packet.
#[derive(Debug, Clone, PartialEq)]
pub struct Wavepacket {
    /// Who propagated it.
    pub solver: Identity,
    /// The final packet.
    pub state: Vec<Complex>,
    /// Population of each electronic state at the end (one entry for one
    /// surface).
    pub populations: Vec<f64>,
    /// `⟨ψ(0)|ψ(kδ)⟩` for `k = 0 … steps`.
    pub autocorrelation: Vec<Complex>,
    /// Pauli rotations per step of the circuit; `None` classically.
    pub rotations_per_step: Option<u64>,
    /// The solver's own error terms.
    pub errors: Vec<ErrorTerm>,
}

/// `V(q) = ½ω q² + (φ_mmm/6) q³ + (φ_mmmm/24) q⁴` along mode `mode` on
/// `grid`, cm⁻¹; the mass for this coordinate is `1/ω`.
///
/// # Errors
/// [`QError::InvalidInput`] for a mode out of range.
pub fn potential_along_mode(
    field: &QuarticForceField,
    mode: usize,
    grid: Grid,
) -> Result<(Vec<f64>, f64)> {
    if mode >= field.modes() {
        return Err(QError::InvalidInput {
            field: "anharmonic.quantum.nuclear.mode".into(),
            message: format!("mode {mode} of {}", field.modes()),
        });
    }
    let omega = field.harmonic()[mode];
    let cubic = field
        .cubic_terms()
        .find(|(i, _)| *i == [mode; 3])
        .map_or(0.0, |(_, v)| v);
    let quartic = field
        .quartic_terms()
        .find(|(i, _)| *i == [mode; 4])
        .map_or(0.0, |(_, v)| v);
    let values = (0..grid.points())
        .map(|j| {
            let q = grid.position(j);
            0.5 * omega * q * q + cubic / 6.0 * q.powi(3) + quartic / 24.0 * q.powi(4)
        })
        .collect();
    Ok((values, 1.0 / omega))
}

/// The classical verdict: the split-operator propagation is exact for the
/// discretisation and cheap while the grid fits.
#[must_use]
pub fn verdict(problem: &WavepacketProblem) -> Verdict {
    let points = 1_usize << problem.propagation.qubits();
    if points <= CLASSICAL_GRID_CEILING {
        Verdict::classical(format!(
            "{points} grid amplitudes propagate by FFT in milliseconds; one coordinate is never \
             a quantum target, which starts at the many-mode grids MCTDH cannot hold"
        ))
    } else {
        Verdict::undetermined("the grid is past a classical vector".to_owned())
    }
}

fn populations(propagation: &Propagation, state: &[Complex]) -> Vec<f64> {
    let points = propagation.grid().points();
    state
        .chunks_exact(points)
        .map(|c| c.iter().map(|z| z.norm_sqr()).sum())
        .collect()
}

fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
}

/// The classical propagation at `δ`, and the norm of its difference from
/// the propagation at `δ/2` over the same time.
fn splitting_estimate(ctx: &Ctx, problem: &WavepacketProblem, at_delta: &[Complex]) -> Result<f64> {
    let p = &problem.propagation;
    let half = Propagation::new(
        p.grid(),
        p.mass(),
        p.surfaces().clone(),
        0.5 * p.time_step(),
    )?;
    let mut state = problem.initial.clone();
    for _ in 0..2 * problem.steps {
        half.classical_step(ctx, &mut state)?;
    }
    Ok(state
        .iter()
        .zip(at_delta)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt())
}

fn common_errors(
    ctx: &Ctx,
    problem: &WavepacketProblem,
    state: &[Complex],
) -> Result<Vec<ErrorTerm>> {
    let splitting = splitting_estimate(ctx, problem, state)?;
    let points = problem.propagation.grid().points();
    let edge = (points / 16).max(1);
    let boundary = state
        .chunks_exact(points)
        .map(|c| {
            c[..edge]
                .iter()
                .chain(&c[points - edge..])
                .map(|z| z.norm_sqr())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    Ok(vec![
        term(
            "splitting",
            splitting,
            "state norm",
            Basis::Heuristic,
            "distance from a classical rerun at half the step: an estimate of the Strang \
             splitting's O(delta^2) global error, not a bound",
        ),
        term(
            "boundary",
            boundary,
            "probability",
            Basis::Measured,
            "probability on the outer eighth of the periodic grid at the end",
        ),
    ])
}

/// FFT split-operator propagation: the classical default.
#[derive(Debug, Clone, Copy, Default)]
pub struct SplitOperator;

impl Solver<WavepacketProblem> for SplitOperator {
    fn identity(&self) -> Identity {
        Identity {
            name: "split_operator",
            module: "qemicore_qir::nuclear",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &WavepacketProblem) -> Result<Wavepacket> {
        problem.validate()?;
        let mut state = problem.initial.clone();
        let mut autocorrelation = vec![Complex::ONE.scale(inner(&state, &state).re)];
        for _ in 0..problem.steps {
            problem.propagation.classical_step(ctx, &mut state)?;
            autocorrelation.push(inner(&problem.initial, &state));
        }
        let errors = common_errors(ctx, problem, &state)?;
        Ok(Wavepacket {
            solver: self.identity(),
            populations: populations(&problem.propagation, &state),
            state,
            autocorrelation,
            rotations_per_step: None,
            errors,
        })
    }
}

/// The first-quantized grid circuit on the statevector.
#[derive(Debug, Clone, Copy, Default)]
pub struct GridCircuit;

impl Solver<WavepacketProblem> for GridCircuit {
    fn identity(&self) -> Identity {
        Identity {
            name: "grid_circuit",
            module: "qemicore_qir::nuclear",
            kind: SolverKind::QuantumSimulated,
        }
    }

    fn admits(&self, problem: &WavepacketProblem) -> Result<()> {
        let qubits = problem.propagation.qubits();
        if qubits > MAX_SIMULATED_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a {qubits}-qubit grid circuit on the statevector"),
                hint: Some(format!(
                    "the simulated grid solver stops at {MAX_SIMULATED_QUBITS} qubits"
                )),
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &WavepacketProblem) -> Result<Wavepacket> {
        problem.validate()?;
        self.admits(problem)?;
        let step = problem.propagation.step_circuit(ctx)?;
        let options = statevector::Options::default();
        let mut state =
            Statevector::from_amplitudes(problem.propagation.qubits(), problem.initial.clone())?;
        let mut autocorrelation = vec![Complex::ONE.scale(state.norm_squared())];
        for _ in 0..problem.steps {
            state = statevector::evolve(ctx, state, &step.circuit, &options)?.state;
            autocorrelation.push(inner(&problem.initial, state.amplitudes()));
        }
        let amplitudes = state.amplitudes().to_vec();
        let mut errors = common_errors(ctx, problem, &amplitudes)?;
        errors.push(term(
            "walsh_truncation",
            step.dropped * f64::from(problem.steps),
            "operator norm",
            Basis::Bound,
            "sum of the Walsh angles below the emission tolerance over all steps: the \
             operator-norm change their omission makes",
        ));
        errors.push(unquantified(
            "measurement",
            "probability",
            "amplitudes are read from the simulator; a device yields the packet's density \
             only by sampling positions",
        ));
        Ok(Wavepacket {
            solver: self.identity(),
            populations: populations(&problem.propagation, &amplitudes),
            state: amplitudes,
            autocorrelation,
            rotations_per_step: Some(step.rotations),
            errors,
        })
    }
}
