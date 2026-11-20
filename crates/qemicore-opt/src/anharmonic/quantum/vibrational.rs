//! Anharmonic fundamentals by bosonic Hamiltonian simulation, against VCI
//! in the same truncated basis.
//!
//! # The quantum solver
//!
//! [`BosonicSimulation`] maps the Watson Hamiltonian into qubits
//! (`qemicore_qir::vibrational`, unary, binary or Gray), removes the identity
//! term (a known energy offset), and lowers one product-formula step `S(δ)` of
//! what remains. It then runs that step `K` times on the native statevector
//! from a basis state of the code space — the harmonic ground state `|0…0⟩`,
//! or the harmonic fundamental `|1_m⟩` of each mode — and records the
//! autocorrelation `C(k) = ⟨ψ₀|S(δ)^k|ψ₀⟩`. On a device that is a Hadamard test
//! per `k`; on the simulator it is read off the amplitudes.
//!
//! `C(k) = Σ_j |⟨j|ψ₀⟩|² e^{−iE_j kδ}`, so its spectrum has a line at every
//! eigenvalue the start overlaps, weighted by the overlap. The line of largest
//! weight is located by a windowed discrete Fourier transform (window
//! `sin⁴(πk/(K−1))`, zero-padded fourfold) and refined to the maximum of the
//! continuous transform by golden-section search. Started from `|1_m⟩` the
//! largest line is the VCI state whose leading configuration is `|1_m⟩` when
//! that configuration holds more than half of it; the fundamental is its
//! energy minus the line found from `|0…0⟩`.
//!
//! # Its errors
//!
//! - **Trotter** (`Bound`): the step `S(δ)` differs from `e^{−iH′δ}` by at
//!   most `δ³S₂` (second order) or `δ²S₁/2` (first) in the operator norm, the
//!   commutator sums of `qemicore_resource::dynamics` over the encoded
//!   operator (Childs *et al.* 2021). The eigenphases of two unitaries that
//!   close can be matched pairwise within that distance (Bhatia and Davis
//!   1984), so each energy is within `δ²S₂` (or `δS₁/2`) of an exact one, and
//!   a fundamental within twice that.
//! - **Resolution** (`Heuristic`): the transform's bin, `2π/(Kδ)`. The
//!   refined peak sits far inside it; the bias left is the leakage of the
//!   other lines through the window's sidelobes, which is not bounded here.
//! - **Leakage** (`Measured`): the probability the Trotterised state leaves
//!   the code space. The canonical term order makes it zero to rounding (see
//!   `qemicore_qir::vibrational`); it is measured on every run so that a
//!   change of order cannot make it silently otherwise.
//! - **Measurement** (no number): the amplitudes are exact; a device would
//!   estimate each `C(k)` from shots.
//!
//! # What is not here
//!
//! - Phase estimation with an ancilla register: the time series reads the
//!   same eigenphases with one register, and is what the statevector affords
//!   within ten qubits.
//! - State preparation of VSCF or correlated starts: basis states only, so a
//!   strongly mixed fundamental (a Fermi resonance) is found only when one
//!   configuration still leads.
//! - The per-mode truncation itself: both solvers see the same `d_m` levels,
//!   and neither converges them.

use std::f64::consts::PI;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::vibrational::{self, BosonicHamiltonian, Encoding, Factor, Product};
use qemicore_qir::{Circuit, trotter};
use qemicore_resource::dynamics::commutator_sums;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::fft::{Direction, Plan};

use super::{Basis, ErrorTerm, Identity, Problem, Solver, SolverKind, Verdict, term, unquantified};
use crate::anharmonic::vci::{self, MAX_CONFIGURATIONS};
use crate::anharmonic::watson::Hamiltonian;

/// Widest register the statevector solver takes.
pub const MAX_SIMULATED_QUBITS: usize = 20;

/// Default number of autocorrelation samples.
pub const DEFAULT_SAMPLES: usize = 2048;

/// Fraction of the aliasing limit `π/λ` the default step takes.
pub const DEFAULT_STEP_FRACTION: f64 = 0.5;

/// The anharmonic fundamentals of a truncated Watson Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct VibrationalProblem {
    /// The Hamiltonian, with its per-mode truncation.
    pub hamiltonian: Hamiltonian,
}

/// Fundamentals and how they were obtained.
#[derive(Debug, Clone, PartialEq)]
pub struct VibrationalSpectrum {
    /// Who solved it.
    pub solver: Identity,
    /// The vibrational ground-state energy in cm⁻¹, zero-point included.
    pub ground: f64,
    /// `ν_m`: the fundamental of each mode above the ground state, cm⁻¹.
    pub fundamentals: Vec<f64>,
    /// Qubits of the encoding; `None` classically.
    pub qubits: Option<usize>,
    /// Non-identity Pauli strings of the encoded operator; `None` classically.
    pub pauli_terms: Option<usize>,
    /// Largest probability outside the code space at the end of a series;
    /// `None` classically.
    pub leakage: Option<f64>,
    /// The solver's own error terms.
    pub errors: Vec<ErrorTerm>,
}

impl Problem for VibrationalProblem {
    type Solution = VibrationalSpectrum;

    fn validate(&self) -> Result<()> {
        Ok(())
    }
}

/// The classical default's verdict: VCI in the full truncated space when it
/// fits [`vci::MAX_CONFIGURATIONS`].
#[must_use]
pub fn verdict(problem: &VibrationalProblem) -> Verdict {
    let levels = problem.hamiltonian.levels();
    let full: usize = levels.iter().map(|d| d - 1).sum();
    match vci::configuration_count(levels, full, usize::MAX) {
        Some(count) => Verdict::classical(format!(
            "VCI holds all {count} configurations of the truncated space exactly; a quantum \
             solver cannot improve on the same truncation"
        )),
        None => Verdict::undetermined(format!(
            "the truncated space exceeds the {MAX_CONFIGURATIONS} configurations VCI \
             diagonalises; whether a quantum solver improves on a smaller VCI needs a \
             resource estimate"
        )),
    }
}

/// The Watson Hamiltonian as a sum of products of one-mode matrices.
///
/// # Errors
/// As [`BosonicHamiltonian::new`].
pub fn bosonic(hamiltonian: &Hamiltonian) -> Result<BosonicHamiltonian> {
    let mut products = Vec::with_capacity(hamiltonian.modes() + hamiltonian.terms().len());
    for mode in 0..hamiltonian.modes() {
        products.push(Product {
            coefficient: 1.0,
            factors: vec![Factor {
                mode,
                matrix: hamiltonian.harmonic_matrix(mode),
            }],
        });
    }
    for monomial in hamiltonian.terms() {
        products.push(Product {
            coefficient: monomial.coefficient,
            factors: monomial
                .powers
                .iter()
                .map(|(mode, power)| Factor {
                    mode: *mode,
                    matrix: hamiltonian.position_power(*mode, *power),
                })
                .collect(),
        });
    }
    BosonicHamiltonian::new(hamiltonian.levels(), products)
}

fn missing_fundamental(mode: usize) -> QError {
    QError::Numeric {
        operation: "anharmonic.quantum.vibrational".into(),
        message: format!(
            "no state has the fundamental of mode {mode} as its leading configuration: the \
             fundamental is mixed past assignment"
        ),
    }
}

/// VCI in the full truncated product space: the classical default.
#[derive(Debug, Clone, Copy, Default)]
pub struct Vci;

impl Solver<VibrationalProblem> for Vci {
    fn identity(&self) -> Identity {
        Identity {
            name: "vci",
            module: "qemicore_opt::anharmonic::vci",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &VibrationalProblem) -> Result<VibrationalSpectrum> {
        let h = &problem.hamiltonian;
        let full: usize = h.levels().iter().map(|d| d - 1).sum();
        let Some(count) = vci::configuration_count(h.levels(), full, usize::MAX) else {
            return Err(QError::Unsupported {
                what: format!(
                    "VCI over more than {MAX_CONFIGURATIONS} configurations of the full \
                     truncated space"
                ),
                hint: Some("truncate the levels or restrict the total quanta".into()),
            });
        };
        let result = vci::run(
            ctx,
            h,
            None,
            &vci::Settings {
                max_total_quanta: full,
                max_excited_modes: usize::MAX,
                states: count,
                convergence_levels: 1,
            },
        )?;
        let ground = result.states[0].energy;
        let mut fundamentals = Vec::with_capacity(h.modes());
        for mode in 0..h.modes() {
            let index = *result
                .fundamental(mode)
                .first()
                .ok_or_else(|| missing_fundamental(mode))?;
            fundamentals.push(result.states[index].energy - ground);
        }
        Ok(VibrationalSpectrum {
            solver: self.identity(),
            ground,
            fundamentals,
            qubits: None,
            pauli_terms: None,
            leakage: None,
            errors: vec![unquantified(
                "per_mode_truncation",
                "cm-1",
                "exact in the truncated product space; the retained levels per mode are the \
                 caller's and are not converged here",
            )],
        })
    }
}

/// The encoded Hamiltonian's Trotter circuit on the statevector, energies
/// from autocorrelation time series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BosonicSimulation {
    /// How levels are written into qubits.
    pub encoding: Encoding,
    /// Autocorrelation samples `K` per series.
    pub samples: usize,
    /// Time per sample `δ` in cm; `None` takes [`DEFAULT_STEP_FRACTION`] of
    /// `π/λ`, the largest step that cannot alias.
    pub time_step: Option<f64>,
    /// Product-formula order, 1 or 2.
    pub order: u32,
}

impl Default for BosonicSimulation {
    fn default() -> Self {
        Self {
            encoding: Encoding::Binary,
            samples: DEFAULT_SAMPLES,
            time_step: None,
            order: 2,
        }
    }
}

/// The encoded operator without its identity term, and that term.
fn shifted(operator: &PauliSum) -> Result<(PauliSum, f64)> {
    let shift = operator.coefficient(&PauliString::IDENTITY).re;
    let mut out = PauliSum::new(operator.qubits())?;
    for (string, coefficient) in operator.terms() {
        if *string != PauliString::IDENTITY {
            out.add(*string, *coefficient);
        }
    }
    Ok((out, shift))
}

/// `sin⁴(πk/(K−1))`.
fn window(k: usize, samples: usize) -> f64 {
    (PI * k as f64 / (samples - 1) as f64).sin().powi(4)
}

/// The energy of the strongest line of `series`, sampled every `delta`, and
/// the transform's bin width.
fn strongest_line(ctx: &Ctx, series: &[Complex], delta: f64) -> Result<(f64, f64)> {
    let samples = series.len();
    let padded = 4 * samples;
    let mut input = vec![[0.0, 0.0]; padded];
    for (k, value) in series.iter().enumerate() {
        let w = window(k, samples);
        input[k] = [w * value.re, w * value.im];
    }
    // Inverse direction: Σ x_k e^{+2πi km/M}, the line at ω = 2πm/(Mδ).
    let plan = Plan::new([padded, 1, 1])?;
    let spectrum = plan.transform(ctx, &input, Direction::Inverse)?;
    let (peak, _) = spectrum
        .values()
        .iter()
        .enumerate()
        .fold((0, -1.0), |best, (m, v)| {
            let power = v[0] * v[0] + v[1] * v[1];
            if power > best.1 { (m, power) } else { best }
        });
    let frequency = |m: usize| {
        let signed = if m < padded / 2 {
            m as f64
        } else {
            m as f64 - padded as f64
        };
        2.0 * PI * signed / (padded as f64 * delta)
    };
    let amplitude = |omega: f64| {
        let mut acc = Complex::ZERO;
        for (k, value) in series.iter().enumerate() {
            let (sin, cos) = (omega * k as f64 * delta).sin_cos();
            acc += (*value * Complex::new(cos, sin)).scale(window(k, samples));
        }
        acc.abs()
    };
    let spacing = 2.0 * PI / (padded as f64 * delta);
    let centre = frequency(peak);
    // Golden-section search for the maximum within one padded bin each side.
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (centre - spacing, centre + spacing);
    let mut a = hi - ratio * (hi - lo);
    let mut b = lo + ratio * (hi - lo);
    let (mut fa, mut fb) = (amplitude(a), amplitude(b));
    for _ in 0..80 {
        if fa < fb {
            lo = a;
            a = b;
            fa = fb;
            b = lo + ratio * (hi - lo);
            fb = amplitude(b);
        } else {
            hi = b;
            b = a;
            fb = fa;
            a = hi - ratio * (hi - lo);
            fa = amplitude(a);
        }
        if hi - lo <= 1e-12 * spacing {
            break;
        }
    }
    Ok((0.5 * (lo + hi), 2.0 * PI / (samples as f64 * delta)))
}

impl BosonicSimulation {
    fn identity_for(encoding: Encoding) -> Identity {
        Identity {
            name: match encoding {
                Encoding::Unary => "bosonic_simulation_unary",
                Encoding::Binary => "bosonic_simulation_binary",
                Encoding::Gray => "bosonic_simulation_gray",
            },
            module: "qemicore_opt::anharmonic::quantum::vibrational",
            kind: SolverKind::QuantumSimulated,
        }
    }

    /// One series from the basis state `start`: the autocorrelation and the
    /// probability left outside the code space.
    fn series(
        ctx: &Ctx,
        step: &Circuit,
        layout: &vibrational::Layout,
        start: usize,
        samples: usize,
    ) -> Result<(Vec<Complex>, f64)> {
        let options = statevector::Options::default();
        let mut state = Statevector::basis(ctx, layout.qubits(), start)?;
        let mut series = Vec::with_capacity(samples);
        for _ in 0..samples {
            series.push(state.amplitudes()[start]);
            state = statevector::evolve(ctx, state, step, &options)?.state;
        }
        let inside: f64 = state
            .amplitudes()
            .iter()
            .enumerate()
            .filter(|(index, _)| layout.decode(*index).is_some())
            .map(|(_, a)| a.norm_sqr())
            .sum();
        Ok((series, (1.0 - inside).max(0.0)))
    }

    /// The error terms of a run with step `delta`, transform bin `bin` and
    /// measured `leakage`.
    fn errors(
        &self,
        operator: &PauliSum,
        delta: f64,
        bin: f64,
        leakage: f64,
    ) -> Result<Vec<ErrorTerm>> {
        let sums = commutator_sums(operator)?;
        let per_energy = if self.order == 1 {
            delta * sums.first / 2.0
        } else {
            delta * delta * sums.second
        };
        Ok(vec![
            term(
                "trotter",
                2.0 * per_energy,
                "cm-1",
                Basis::Bound,
                format!(
                    "per fundamental: twice the eigenphase bound {per_energy:.3e} cm-1 of one \
                     order-{} step of delta = {delta:.4e} cm (operator-norm error of the step \
                     from the commutator sums, Childs et al. 2021; eigenphases matched within \
                     it, Bhatia and Davis 1984)",
                    self.order
                ),
            ),
            term(
                "fourier_resolution",
                bin,
                "cm-1",
                Basis::Heuristic,
                format!(
                    "bin width 2 pi/(K delta) of {} samples; the peak is refined inside it, \
                     and the residual bias from other lines' sidelobes is not bounded",
                    self.samples
                ),
            ),
            term(
                "leakage",
                leakage,
                "probability",
                Basis::Measured,
                format!(
                    "largest probability outside the {} code space at the end of a series; \
                     the exact evolution has none",
                    self.encoding.name()
                ),
            ),
            unquantified(
                "measurement",
                "cm-1",
                "the autocorrelation is read from the simulated amplitudes; a device would \
                 estimate each sample by a Hadamard test, and that shot noise is not included",
            ),
            unquantified(
                "per_mode_truncation",
                "cm-1",
                "the same truncated space as the classical default; not converged here",
            ),
        ])
    }
}

impl Solver<VibrationalProblem> for BosonicSimulation {
    fn identity(&self) -> Identity {
        Self::identity_for(self.encoding)
    }

    fn admits(&self, problem: &VibrationalProblem) -> Result<()> {
        let qubits: usize = problem
            .hamiltonian
            .levels()
            .iter()
            .map(|d| self.encoding.qubits(*d))
            .sum();
        if qubits > MAX_SIMULATED_QUBITS {
            return Err(QError::Unsupported {
                what: format!(
                    "a {}-encoded statevector of {qubits} qubits",
                    self.encoding.name()
                ),
                hint: Some(format!(
                    "the simulated bosonic solver stops at {MAX_SIMULATED_QUBITS} qubits"
                )),
            });
        }
        if self.samples < 16 || !(self.order == 1 || self.order == 2) {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.vibrational".into(),
                message: "at least 16 samples and order 1 or 2".into(),
            });
        }
        if let Some(step) = self.time_step
            && !(step.is_finite() && step > 0.0)
        {
            return Err(QError::InvalidInput {
                field: "anharmonic.quantum.vibrational.time_step".into(),
                message: format!("time step {step} must be positive and finite"),
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &VibrationalProblem) -> Result<VibrationalSpectrum> {
        self.admits(problem)?;
        let h = &problem.hamiltonian;
        let encoded = vibrational::encode(ctx, &bosonic(h)?, self.encoding)?;
        let (operator, shift) = shifted(&encoded.operator)?;
        let lambda = operator.one_norm();
        if lambda == 0.0 {
            return Err(QError::Unsupported {
                what: "a time series of a Hamiltonian that is a multiple of the identity".into(),
                hint: None,
            });
        }
        let limit = PI / lambda;
        let delta = self.time_step.unwrap_or(DEFAULT_STEP_FRACTION * limit);
        let step = trotter::run(
            ctx,
            &operator,
            delta,
            trotter::Options {
                order: self.order,
                steps: 1,
            },
        )?
        .circuit;
        let layout = &encoded.layout;
        let mut starts = vec![vec![0; h.modes()]];
        for mode in 0..h.modes() {
            let mut occupation = vec![0; h.modes()];
            occupation[mode] = 1;
            starts.push(occupation);
        }
        let mut energies = Vec::with_capacity(starts.len());
        let mut leakage = 0.0_f64;
        let mut bin = 0.0;
        for occupation in &starts {
            ctx.check_cancelled()?;
            let start = layout.index(occupation)?;
            let (series, leaked) = Self::series(ctx, &step, layout, start, self.samples)?;
            let (energy, width) = strongest_line(ctx, &series, delta)?;
            energies.push(shift + energy);
            leakage = leakage.max(leaked);
            bin = width;
        }
        let ground = energies[0];
        let fundamentals: Vec<f64> = energies[1..].iter().map(|e| e - ground).collect();
        let errors = self.errors(&operator, delta, bin, leakage)?;
        Ok(VibrationalSpectrum {
            solver: self.identity(),
            ground,
            fundamentals,
            qubits: Some(layout.qubits()),
            pauli_terms: Some(operator.len()),
            leakage: Some(leakage),
            errors,
        })
    }
}
