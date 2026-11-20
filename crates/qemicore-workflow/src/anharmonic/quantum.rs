//! The quantum steps of an anharmonic job (research track):
//! bosonic Hamiltonian simulation of the truncated Watson Hamiltonian
//! (`engine.anharmonic.quantum = true`) and a nuclear wavepacket along one
//! normal mode of the force field (`engine.anharmonic.wavepacket`).
//!
//! The solvers live in `qemicore_opt::anharmonic::quantum`, each behind its
//! seam with a classical default and a [`Registry`]; this module hands them
//! the job's Hamiltonian and force field, selects through the registry, and
//! copies back what they returned with the [`Choice`] of each selection.
//!
//! # The vibrational problem
//!
//! The Watson Hamiltonian the job's VCI diagonalises — the same force field,
//! the same `levels` per mode — is handed whole to the seam's two solvers:
//! [`Vci`] in the full truncated product space (the classical default) and
//! [`BosonicSimulation`] (binary encoding, the library's sample count and
//! step), selected under a quantum verdict because the job asked for it. VCI
//! in the full space runs beside it either way, so the result always holds
//! the comparison. The fault-tolerant cost of the same encoded operator is
//! `qemicore_resource::bosonic::run` at a resolution of [`RESOLUTION`] cm⁻¹,
//! a Trotter error of [`TROTTER_ERROR`] and a synthesis error of
//! [`SYNTHESIS_ERROR`], second order — the job layer's fixed choices, stated
//! in the block.
//!
//! # The wavepacket
//!
//! The mode's anharmonic cut `V(q) = ½ωq² + φ_mmm q³/6 + φ_mmmm q⁴/24`
//! ([`potential_along_mode`]) on a periodic grid of `2^qubits` points over
//! `[−extent, extent)` in the dimensionless normal coordinate, mass `1/ω`;
//! the initial packet is the harmonic ground state displaced to `q =
//! displacement`. The FFT split-operator ([`SplitOperator`]) is the classical
//! default and the first-quantized grid circuit ([`GridCircuit`]) the
//! quantum solver, run when `quantum = true`; the classical propagation is
//! then run too and the largest amplitude difference reported — they are the
//! same discretised propagator.
//!
//! # What is not here
//!
//! - Shot noise: every quantum solver reads amplitudes off the simulator.
//! - The vibrational step's controls (encoding, samples, time step): the
//!   library's defaults run; the cost is the samples times the series.
//! - Two coupled surfaces in a wavepacket: an anharmonic job has one
//!   electronic state.
//! - An advantage claim: [`vibrational::verdict`] and [`nuclear::verdict`]
//!   say classical whenever the classical solver holds the problem, and the
//!   block records that verdict beside the job's.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::quantum_solvers::{
    AnharmonicQuantumInfo, AnharmonicWavepacketSpec, BosonicSimulationCost, SolverErrorTerm,
    WavepacketInfo,
};
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_opt::anharmonic::force_field::QuarticForceField;
use qemicore_opt::anharmonic::quantum::nuclear::{
    self, GridCircuit, SplitOperator, WavepacketProblem, potential_along_mode,
};
use qemicore_opt::anharmonic::quantum::vibrational::{
    self, BosonicSimulation, Vci, VibrationalProblem,
};
use qemicore_opt::anharmonic::quantum::{
    Basis, Choice, ErrorTerm, Registry, Route, Solver, Verdict,
};
use qemicore_opt::anharmonic::{vci, watson};
use qemicore_qir::nuclear::{Grid, Propagation, Surfaces};
use qemicore_qir::vibrational::{Encoding, encode};
use qemicore_resource::dynamics::Order;

/// Spectral resolution the bosonic cost is stated for, cm⁻¹.
pub(crate) const RESOLUTION: f64 = 1.0;

/// Operator-norm Trotter error of the costed evolution.
pub(crate) const TROTTER_ERROR: f64 = 1e-2;

/// Rotation-synthesis error of the costed evolution.
pub(crate) const SYNTHESIS_ERROR: f64 = 1e-2;

/// Grid qubits of a wavepacket when the job names none.
pub(crate) const DEFAULT_QUBITS: usize = 7;

/// Half-width of the grid, dimensionless, when the job names none.
pub(crate) const DEFAULT_EXTENT: f64 = 7.0;

/// Centre of the initial packet when the job names none.
pub(crate) const DEFAULT_DISPLACEMENT: f64 = 1.0;

/// Steps of a wavepacket when the job names none.
pub(crate) const DEFAULT_STEPS: u32 = 40;

/// Steps per harmonic period of the default time step.
pub(crate) const STEPS_PER_PERIOD: f64 = 40.0;

/// Most steps a wavepacket takes.
pub(crate) const MAX_STEPS: u32 = 100_000;

/// The resolved wavepacket controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Wavepacket {
    pub(crate) mode: usize,
    pub(crate) qubits: usize,
    pub(crate) extent: f64,
    pub(crate) displacement: f64,
    pub(crate) steps: u32,
    /// `None`: a fortieth of the mode's harmonic period, known after the
    /// Hessian.
    pub(crate) time_step: Option<f64>,
    pub(crate) quantum: bool,
}

fn invalid(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("engine.anharmonic.wavepacket.{member}"),
        message,
    }
}

/// Resolve `engine.anharmonic.wavepacket`.
///
/// # Errors
/// `INVALID_INPUT` naming the member for a value out of range.
pub(crate) fn wavepacket_controls(block: &AnharmonicWavepacketSpec) -> Result<Wavepacket> {
    let qubits = block.qubits.unwrap_or(DEFAULT_QUBITS);
    if !(2..=nuclear::MAX_SIMULATED_QUBITS).contains(&qubits) {
        return Err(invalid(
            "qubits",
            format!(
                "between 2 and {} grid qubits (the grid circuit's ceiling); got {qubits}",
                nuclear::MAX_SIMULATED_QUBITS
            ),
        ));
    }
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let extent = block.extent.unwrap_or(DEFAULT_EXTENT);
    if !positive(extent) {
        return Err(invalid(
            "extent",
            format!("a positive finite half-width; got {extent:e}"),
        ));
    }
    let displacement = block.displacement.unwrap_or(DEFAULT_DISPLACEMENT);
    if !(displacement.is_finite() && displacement.abs() < extent) {
        return Err(invalid(
            "displacement",
            format!("a centre inside the grid (|d| < extent = {extent}); got {displacement:e}"),
        ));
    }
    let steps = block.steps.unwrap_or(DEFAULT_STEPS);
    if !(1..=MAX_STEPS).contains(&steps) {
        return Err(invalid(
            "steps",
            format!("between 1 and {MAX_STEPS}; got {steps}"),
        ));
    }
    if let Some(dt) = block.time_step
        && !positive(dt)
    {
        return Err(invalid(
            "time_step",
            format!("a positive finite step in cm; got {dt:e}"),
        ));
    }
    Ok(Wavepacket {
        mode: block.mode,
        qubits,
        extent,
        displacement,
        steps,
        time_step: block.time_step,
        quantum: block.quantum.unwrap_or(false),
    })
}

/// The block the canonical document carries: every control resolved but the
/// time step, whose default needs the mode's wavenumber; `quantum` written
/// only when true.
pub(crate) fn canonical_wavepacket(resolved: &Wavepacket) -> AnharmonicWavepacketSpec {
    AnharmonicWavepacketSpec {
        mode: resolved.mode,
        qubits: Some(resolved.qubits),
        extent: Some(resolved.extent),
        displacement: Some(resolved.displacement),
        steps: Some(resolved.steps),
        time_step: resolved.time_step,
        quantum: resolved.quantum.then_some(true),
    }
}

/// The mode exists: checked once the mode count is known.
///
/// # Errors
/// `INVALID_INPUT` for a mode out of range.
pub(crate) fn admit_mode(resolved: &Wavepacket, modes: usize) -> Result<()> {
    if resolved.mode >= modes {
        return Err(invalid(
            "mode",
            format!(
                "mode {} of a molecule with {modes} vibrational modes (zero-based)",
                resolved.mode
            ),
        ));
    }
    Ok(())
}

/// The full truncated space VCI must hold for the comparison: refused before
/// the force field when it does not fit.
///
/// # Errors
/// `INVALID_INPUT` naming `engine.anharmonic.quantum`.
pub(crate) fn admit_vibrational(levels: usize, modes: usize) -> Result<()> {
    let per_mode = vec![levels; modes];
    let full: usize = per_mode.iter().map(|d| d - 1).sum();
    if vci::configuration_count(&per_mode, full, usize::MAX).is_none() {
        return Err(QError::InvalidInput {
            field: "engine.anharmonic.quantum".into(),
            message: format!(
                "the bosonic simulation is compared with VCI in the full truncated space, \
                 {levels}^{modes} configurations, above VCI's {}; lower engine.anharmonic.levels",
                vci::MAX_CONFIGURATIONS
            ),
        });
    }
    Ok(())
}

fn basis_name(basis: Basis) -> &'static str {
    match basis {
        Basis::Measured => "measured",
        Basis::Bound => "bound",
        Basis::Heuristic => "heuristic",
    }
}

fn terms(list: &[ErrorTerm]) -> Vec<SolverErrorTerm> {
    list.iter()
        .map(|t| SolverErrorTerm {
            name: t.name.into(),
            value: t.value,
            unit: t.unit.into(),
            basis: basis_name(t.basis).into(),
            detail: t.detail.clone(),
        })
        .collect()
}

fn verdict_line(verdict: &Verdict) -> String {
    format!("{:?}: {}", verdict.route, verdict.reason)
}

/// Whether the quantum route ran.
fn quantum_ran(choice: &Choice) -> bool {
    choice.verdict.route == Route::Quantum && !choice.fallback
}

/// Bosonic simulation of `hamiltonian` beside VCI in the same space, with
/// its fault-tolerant cost.
///
/// # Errors
/// What the solvers, the encoding and the cost model refuse.
pub(crate) fn vibrational(
    ctx: &Ctx,
    hamiltonian: &watson::Hamiltonian,
    levels: usize,
) -> Result<AnharmonicQuantumInfo> {
    let ctx = ctx.child("anharmonic/quantum");
    let problem = VibrationalProblem {
        hamiltonian: hamiltonian.clone(),
    };
    let library = vibrational::verdict(&problem);
    let classical = Vci;
    let simulation = BosonicSimulation::default();
    let registry = Registry::new(&classical)?.with(&simulation);
    let verdict = Verdict::quantum(
        "engine.anharmonic.quantum = true: the job asked for the bosonic simulation (research; \
         amplitudes read off the statevector, no resource estimate compared)",
    );
    let outcome = registry.solve(&ctx, &verdict, &problem)?;
    let exact = if quantum_ran(&outcome.choice) {
        Vci.solve(&ctx, &problem)?
    } else {
        outcome.solution.clone()
    };
    let encoded = encode(&ctx, &vibrational::bosonic(hamiltonian)?, Encoding::Binary)?;
    let time = qemicore_resource::bosonic::time_for_resolution(RESOLUTION)?;
    let cost = qemicore_resource::bosonic::run(
        &encoded.operator,
        &qemicore_resource::bosonic::Settings {
            time,
            trotter_error: TROTTER_ERROR,
            synthesis_error: SYNTHESIS_ERROR,
            order: Order::Second,
        },
    )?;
    let solution = &outcome.solution;
    Ok(AnharmonicQuantumInfo {
        track: "research".into(),
        choice: outcome.choice.summary(),
        library_verdict: verdict_line(&library),
        solver: solution.solver.label(),
        levels,
        ground: solution.ground,
        fundamentals: solution.fundamentals.clone(),
        vci_fundamentals: exact.fundamentals.clone(),
        vci_ground: exact.ground,
        qubits: solution.qubits,
        pauli_terms: solution.pauli_terms,
        leakage: solution.leakage,
        errors: terms(&solution.errors),
        resource: BosonicSimulationCost {
            encoding: Encoding::Binary.name().into(),
            qubits: cost.qubits,
            terms: cost.terms,
            one_norm: cost.one_norm,
            resolution: RESOLUTION,
            time,
            trotter_error: TROTTER_ERROR,
            synthesis_error: SYNTHESIS_ERROR,
            order: 2,
            steps: cost.dynamics.steps,
            rotations: cost.rotations,
            t_per_rotation: cost.t_per_rotation,
            t_count: cost.t_count,
            model: cost.model,
        },
    })
}

/// The harmonic ground state of the coordinate, displaced to `centre`, on
/// `grid`, normalised.
fn packet(grid: Grid, centre: f64) -> Vec<Complex> {
    let mut psi: Vec<Complex> = (0..grid.points())
        .map(|j| {
            let x = grid.position(j) - centre;
            Complex::real((-0.5 * x * x).exp())
        })
        .collect();
    let norm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    for z in &mut psi {
        *z = z.scale(1.0 / norm);
    }
    psi
}

/// Propagate the packet of `resolved` along its mode of `field`.
///
/// # Errors
/// What the grid, the propagation and the solvers refuse.
#[allow(clippy::cast_precision_loss, reason = "a grid of at most 2^16 points")]
pub(crate) fn wavepacket(
    ctx: &Ctx,
    field: &QuarticForceField,
    resolved: &Wavepacket,
) -> Result<WavepacketInfo> {
    let ctx = ctx.child("anharmonic/wavepacket");
    admit_mode(resolved, field.modes())?;
    let points = (1_usize << resolved.qubits) as f64;
    let grid = Grid {
        qubits: resolved.qubits,
        start: -resolved.extent,
        spacing: 2.0 * resolved.extent / points,
    };
    let harmonic = field.harmonic()[resolved.mode];
    let (potential, mass) = potential_along_mode(field, resolved.mode, grid)?;
    let time_step = resolved
        .time_step
        .unwrap_or(2.0 * std::f64::consts::PI / harmonic / STEPS_PER_PERIOD);
    let propagation = Propagation::new(grid, mass, Surfaces::Single(potential), time_step)?;
    let problem = WavepacketProblem {
        propagation,
        initial: packet(grid, resolved.displacement),
        steps: resolved.steps,
    };
    let classical = SplitOperator;
    let circuit = GridCircuit;
    let registry = Registry::new(&classical)?.with(&circuit);
    let verdict = if resolved.quantum {
        Verdict::quantum(
            "engine.anharmonic.wavepacket.quantum = true: the job asked for the grid circuit \
             (research; amplitudes read off the statevector)",
        )
    } else {
        nuclear::verdict(&problem)
    };
    let outcome = registry.solve(&ctx, &verdict, &problem)?;
    let solution = &outcome.solution;
    let ran_quantum = quantum_ran(&outcome.choice);
    let classical_deviation = if ran_quantum {
        let reference = SplitOperator.solve(&ctx, &problem)?;
        Some(
            reference
                .state
                .iter()
                .zip(&solution.state)
                .fold(0.0_f64, |m, (a, b)| m.max((*a - *b).abs())),
        )
    } else {
        None
    };
    let final_norm = solution
        .state
        .iter()
        .map(|z| z.norm_sqr())
        .sum::<f64>()
        .sqrt();
    let final_position = solution
        .state
        .iter()
        .enumerate()
        .map(|(j, z)| z.norm_sqr() * grid.position(j))
        .sum::<f64>()
        / (final_norm * final_norm);
    Ok(WavepacketInfo {
        track: if ran_quantum { "research" } else { "classical" }.into(),
        choice: outcome.choice.summary(),
        solver: solution.solver.label(),
        mode: resolved.mode,
        harmonic,
        qubits: resolved.qubits,
        start: grid.start,
        spacing: grid.spacing,
        mass,
        time_step,
        steps: resolved.steps,
        displacement: resolved.displacement,
        autocorrelation: solution.autocorrelation.iter().map(|z| z.abs()).collect(),
        final_position,
        final_norm,
        rotations_per_step: solution.rotations_per_step,
        classical_deviation,
        errors: terms(&solution.errors),
    })
}

/// What the capabilities document says of the two steps.
pub(crate) fn capabilities() -> serde_json::Value {
    let simulation = BosonicSimulation::default();
    serde_json::json!({
        "track": "research",
        "quantum": {
            "request": "engine.anharmonic.quantum = true (written only when true)",
            "library": "qemicore_opt::anharmonic::quantum::vibrational: BosonicSimulation against Vci in the full truncated space, through its Registry under a quantum verdict",
            "solver": {
                "encoding": simulation.encoding.name(),
                "samples": simulation.samples,
                "order": simulation.order,
                "max_qubits": vibrational::MAX_SIMULATED_QUBITS
            },
            "comparison": "VCI in the full truncated space of the job's levels runs beside it; more than vci::MAX_CONFIGURATIONS configurations are refused before the force field",
            "cost": {
                "library": "qemicore_resource::bosonic::run on the binary-encoded operator",
                "resolution_cm1": RESOLUTION,
                "trotter_error": TROTTER_ERROR,
                "synthesis_error": SYNTHESIS_ERROR,
                "order": 2
            },
            "result": "anharmonic.quantum: the choice record, the library's own verdict, ground and fundamentals of the solver and of VCI, qubits, Pauli terms, leakage, the solver's terms and the cost"
        },
        "wavepacket": {
            "request": "engine.anharmonic.wavepacket = {mode, qubits, extent, displacement, steps, time_step, quantum}",
            "defaults": {
                "qubits": DEFAULT_QUBITS,
                "extent": DEFAULT_EXTENT,
                "displacement": DEFAULT_DISPLACEMENT,
                "steps": DEFAULT_STEPS,
                "time_step": "the mode's harmonic period over 40",
                "quantum": false
            },
            "max_qubits": nuclear::MAX_SIMULATED_QUBITS,
            "max_steps": MAX_STEPS,
            "library": "qemicore_opt::anharmonic::quantum::nuclear: SplitOperator (classical default) and GridCircuit (quantum = true), potential_along_mode on the job's force field",
            "result": "anharmonic.wavepacket: the choice record, grid, mass, step, |autocorrelation| per step, the final position and norm, rotations per step and the deviation from the split-operator when the circuit ran, the solver's terms"
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two modes of the model force field of the library's own tests.
    fn field() -> QuarticForceField {
        QuarticForceField::new(
            &[820.0, 1310.0],
            &[
                ([0, 0, 0], -70.0),
                ([1, 1, 1], 95.0),
                ([0, 0, 1], 42.0),
                ([0, 1, 1], 28.0),
            ],
            &[
                ([0, 0, 0, 0], 9.0),
                ([1, 1, 1, 1], 14.0),
                ([0, 0, 1, 1], -5.0),
                ([0, 0, 0, 1], 3.0),
            ],
        )
        .expect("a field")
    }

    /// The bosonic simulation of three levels a mode is VCI within the
    /// solver's Trotter bound, the choice is quantum and recorded, and the
    /// cost is the binary operator's.
    #[test]
    fn the_vibrational_step_is_the_seam_under_a_quantum_verdict() {
        let ctx = Ctx::new();
        let hamiltonian = watson::from_force_field(&field(), &[3, 3]).expect("hamiltonian");
        let found = vibrational(&ctx, &hamiltonian, 3).expect("solved");
        assert!(
            found.solver.starts_with("bosonic_simulation_binary"),
            "{}",
            found.solver
        );
        assert!(found.choice.contains("Quantum verdict"), "{}", found.choice);
        assert!(
            found.library_verdict.starts_with("Classical"),
            "{}",
            found.library_verdict
        );
        let bound = found
            .errors
            .iter()
            .find(|t| t.name == "trotter")
            .and_then(|t| t.value)
            .expect("the bound");
        for (q, c) in found.fundamentals.iter().zip(&found.vci_fundamentals) {
            assert!((q - c).abs() <= 2.0 * bound, "{q} vs {c}");
        }
        assert_eq!((found.qubits, found.resource.qubits), (Some(4), 4));
        assert!(found.resource.steps > 0 && found.resource.t_count > 0);
    }

    /// The grid circuit is the split-operator propagation to rounding; the
    /// classical default runs when the job does not ask.
    #[test]
    fn the_wavepacket_step_runs_either_solver() {
        let ctx = Ctx::new();
        let block = AnharmonicWavepacketSpec {
            mode: 0,
            qubits: Some(6),
            extent: None,
            displacement: None,
            steps: Some(10),
            time_step: None,
            quantum: Some(true),
        };
        let resolved = wavepacket_controls(&block).expect("controls");
        let circuit = wavepacket(&ctx, &field(), &resolved).expect("propagated");
        assert!(
            circuit.solver.starts_with("grid_circuit"),
            "{}",
            circuit.solver
        );
        assert!(circuit.classical_deviation.expect("compared") < 1e-10);
        assert!((circuit.final_norm - 1.0).abs() < 1e-10);
        let classical = wavepacket(
            &ctx,
            &field(),
            &Wavepacket {
                quantum: false,
                ..resolved
            },
        )
        .expect("propagated");
        assert!(
            classical.solver.starts_with("split_operator"),
            "{}",
            classical.solver
        );
        assert_eq!(classical.track, "classical");
        assert!(classical.classical_deviation.is_none());
        for (a, b) in circuit
            .autocorrelation
            .iter()
            .zip(&classical.autocorrelation)
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
}
