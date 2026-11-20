//! First-quantized nuclear wavepacket dynamics on a grid, as circuits: one
//! surface (Kassal *et al.* 2008) or two diabatic surfaces coupled by a
//! potential (the nonadiabatic case of Ollitrault *et al.* 2020).
//!
//! # The grid and the register
//!
//! One nuclear coordinate on `N = 2^n` equally spaced points
//! `x_j = x_0 + j·Δx`, the index `j` held in `n` qubits, qubit `b` its bit
//! `b`. The momenta of the periodic grid are `p_k = 2π k_s / (N Δx)` with
//! `k_s` the signed (two's-complement) reading of `k`. With two electronic
//! states one more qubit, the highest, holds the state: index `j + N·e`.
//!
//! # The propagator
//!
//! The split-operator (Strang) step for `H = T(p) + V(x)`,
//!
//! ```text
//! U(δ) = e^{−iVδ/2} · F† e^{−iT(p)δ} F · e^{−iVδ/2}
//! ```
//!
//! is exact on the grid up to the splitting, `O(δ³)` per step. Its classical
//! form ([`Propagation::classical_step`]) applies the potential pointwise and
//! the kinetic factor between two FFTs (`qemicore_tensor::fft`). Its quantum
//! form ([`Propagation::step_circuit`]) is the same product as a circuit:
//!
//! - **Diagonal phases** — the potential in the position register, the kinetic
//!   energy in the momentum register — are emitted *exactly* by
//!   [`diagonal`]: a diagonal unitary `diag(e^{−iφ_j})` is
//!   `e^{−iθ_0} Π_S e^{−iθ_S Z_S}` with `θ_S` the Walsh–Hadamard transform of
//!   `φ`, and each `Z_S` exponential is a CX ladder and one `Rz`
//!   ([`crate::pauli_rotation::emit`]). Kassal *et al.* compute `V(x)` into an
//!   ancilla register by reversible arithmetic and kick back its phase; the
//!   Walsh form needs no ancilla and is exact for any sampled potential, at
//!   up to `2^n − 1` rotations, and it is what a simulator of ≤ 20 qubits wants.
//!   The kinetic energy is quadratic in the bits of `k_s`, so its transform
//!   has at most `n(n+1)/2` non-zero angles: one- and two-qubit `Z` strings.
//! - **The basis change** is the quantum Fourier transform
//!   ([`crate::fourier`]). It carries `e^{+2πi xy/N}`, the inverse DFT's sign;
//!   `T(p)` is even in `p`, and the grid's `k ↦ −k` maps the momentum set to
//!   itself, so `F T F†` and `F† T F` are the same operator and the circuit
//!   equals the classical step.
//!
//! The two forms agree to rounding — the tests hold them to `1e-10` — which is
//! the claim: the quantum algorithm is the classical one, executed on the
//! amplitudes of a register.
//!
//! # Two coupled surfaces
//!
//! The potential is a `2 × 2` matrix per grid point,
//! `V(x) = a + b Z + c X` on the electronic qubit with `a = (V₁₁+V₂₂)/2`,
//! `b = (V₁₁−V₂₂)/2`, `c = V₁₂`. Its exponential is exact per point:
//! `e^{−iτV} = R_y(θ) e^{−iτ(a + rZ)} R_y(−θ)` with `r = √(b²+c²)` and
//! `θ = atan2(c, b)`. A rotation `R_y(θ(x))` multiplexed over the grid is
//! `S H · [diagonal e^{−iθ(x)Z/2}] · H S†` on the electronic qubit, so the
//! whole coupled step is again diagonals, single-qubit Cliffords and the
//! Fourier transform. The kinetic factor acts on the position qubits alone:
//! both diabatic states carry the same nuclear mass.
//!
//! # What is not here
//!
//! - More than one nuclear dimension. A `d`-dimensional grid is `d` registers
//!   and a `d`-register kinetic diagonal; not built.
//! - The reversible-arithmetic potential oracle of Kassal *et al.*, and with
//!   it any gate count that scales polynomially in `n` for a smooth potential:
//!   the Walsh form costs `2^n − 1` rotations for a generic one.
//! - Absorbing boundaries: the grid is periodic, and a packet that reaches its
//!   edge re-enters from the other side.
//! - The splitting error itself. Both forms make it; the caller measures it by
//!   halving the step.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString};
use qemicore_tensor::fft::{Direction, Plan};

use crate::circuit::{Circuit, Gate};
use crate::fourier::Fourier;
use crate::pauli_rotation::emit;
use crate::program::{Counts, Layout, Lowered, admit};

/// Most position qubits: `2^20` grid points is what the reference action of
/// [`crate::unitary`] admits, and a Walsh diagonal past it is `10⁶` rotations.
pub const MAX_POSITION_QUBITS: usize = 16;

/// Walsh angles at or below this fraction of the largest are not emitted;
/// they are the round-off of the transform, and dropping them changes the
/// operator by at most their sum, which [`Step::dropped`] reports.
pub const WALSH_TOLERANCE: f64 = 1e-14;

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// `exp(i·θ)`.
fn cis(theta: f64) -> Complex {
    let (sin, cos) = theta.sin_cos();
    Complex::new(cos, sin)
}

/// A periodic grid of `2^qubits` points `x_j = start + j·spacing`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    /// Position qubits `n`.
    pub qubits: usize,
    /// `x_0`.
    pub start: f64,
    /// `Δx > 0`.
    pub spacing: f64,
}

impl Grid {
    /// Number of points `N = 2^n`.
    #[must_use]
    pub const fn points(&self) -> usize {
        1 << self.qubits
    }

    /// `x_j`.
    #[must_use]
    pub fn position(&self, j: usize) -> f64 {
        self.start + j as f64 * self.spacing
    }

    /// `p_k = 2π k_s / (N Δx)`, `k_s` the two's-complement reading of `k`.
    #[must_use]
    pub fn momentum(&self, k: usize) -> f64 {
        let n = self.points();
        let signed = if k < n / 2 {
            k as f64
        } else {
            k as f64 - n as f64
        };
        2.0 * std::f64::consts::PI * signed / (n as f64 * self.spacing)
    }

    fn validate(&self) -> Result<()> {
        let usable = (1..=MAX_POSITION_QUBITS).contains(&self.qubits)
            && self.start.is_finite()
            && self.spacing.is_finite()
            && self.spacing > 0.0;
        if !usable {
            return Err(invalid(
                "nuclear.grid",
                format!(
                    "a grid needs 1..={MAX_POSITION_QUBITS} qubits, a finite start and a \
                     positive finite spacing"
                ),
            ));
        }
        Ok(())
    }
}

/// The potential: one surface, or two diabatic surfaces and their coupling.
#[derive(Debug, Clone, PartialEq)]
pub enum Surfaces {
    /// `V(x_j)` on the grid.
    Single(Vec<f64>),
    /// Diabatic `V₁₁`, `V₂₂` and the coupling `V₁₂` on the grid.
    Coupled {
        /// `V₁₁(x_j)`, the state of electronic qubit `0`.
        lower: Vec<f64>,
        /// `V₂₂(x_j)`, the state of electronic qubit `1`.
        upper: Vec<f64>,
        /// `V₁₂(x_j)`.
        coupling: Vec<f64>,
    },
}

/// One split-operator propagation: grid, mass, surfaces and step.
#[derive(Debug, Clone, PartialEq)]
pub struct Propagation {
    grid: Grid,
    mass: f64,
    surfaces: Surfaces,
    time_step: f64,
}

/// One step as a circuit, with what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The circuit on [`Propagation::qubits`].
    pub circuit: Circuit,
    /// `Z`-string rotations emitted.
    pub rotations: u64,
    /// Fourier transforms, forward or inverse.
    pub fourier: u64,
    /// `Σ|θ|` of the Walsh angles dropped by [`WALSH_TOLERANCE`]: a bound on
    /// the operator-norm change their omission makes.
    pub dropped: f64,
}

impl Propagation {
    /// A propagation of `time_step` per step.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a malformed grid, a mass or step that is
    /// not positive and finite, or surfaces that do not have one finite value
    /// per grid point.
    pub fn new(grid: Grid, mass: f64, surfaces: Surfaces, time_step: f64) -> Result<Self> {
        grid.validate()?;
        if !(mass.is_finite() && mass > 0.0 && time_step.is_finite() && time_step > 0.0) {
            return Err(invalid(
                "nuclear.propagation",
                "the mass and the time step must be positive and finite",
            ));
        }
        let n = grid.points();
        let fits = |v: &Vec<f64>| v.len() == n && v.iter().all(|x| x.is_finite());
        let ok = match &surfaces {
            Surfaces::Single(v) => fits(v),
            Surfaces::Coupled {
                lower,
                upper,
                coupling,
            } => fits(lower) && fits(upper) && fits(coupling),
        };
        if !ok {
            return Err(invalid(
                "nuclear.surfaces",
                format!("every surface needs {n} finite values, one per grid point"),
            ));
        }
        Ok(Self {
            grid,
            mass,
            surfaces,
            time_step,
        })
    }

    /// The grid.
    #[must_use]
    pub const fn grid(&self) -> Grid {
        self.grid
    }

    /// The nuclear mass.
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// The step `δ`.
    #[must_use]
    pub const fn time_step(&self) -> f64 {
        self.time_step
    }

    /// The surfaces.
    #[must_use]
    pub const fn surfaces(&self) -> &Surfaces {
        &self.surfaces
    }

    /// Whether two electronic states are carried.
    #[must_use]
    pub const fn coupled(&self) -> bool {
        matches!(self.surfaces, Surfaces::Coupled { .. })
    }

    /// Qubits: the position register, and the electronic qubit when coupled.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.grid.qubits + if self.coupled() { 1 } else { 0 }
    }

    fn kinetic_phases(&self) -> Vec<f64> {
        (0..self.grid.points())
            .map(|k| {
                let p = self.grid.momentum(k);
                p * p / (2.0 * self.mass) * self.time_step
            })
            .collect()
    }

    /// One step `e^{−iVδ/2} F† e^{−iTδ} F e^{−iVδ/2}` as a circuit.
    ///
    /// # Errors
    /// [`QError::Unsupported`] or [`QError::MemoryExceeded`] from the gate
    /// ceiling and budget; [`QError::Cancelled`].
    pub fn step_circuit(&self, ctx: &Ctx) -> Result<Step> {
        let n = self.grid.qubits;
        let points = self.grid.points() as u64;
        let rotations_bound = 4 * points * u64::from(self.coupled()) + 2 * points + 2;
        admit(ctx, rotations_bound.saturating_mul(4 * n as u64 + 6))?;
        let mut circuit = Circuit::new(self.qubits(), 0)?;
        let position: Vec<usize> = (0..n).collect();
        let mut step = Step {
            circuit: Circuit::new(0, 0)?,
            rotations: 0,
            fourier: 2,
            dropped: 0.0,
        };
        let half = 0.5 * self.time_step;
        self.potential(ctx, &mut circuit, half, &mut step)?;
        Fourier::new(n, false)?.emit(ctx, &mut circuit, &position)?;
        let (count, dropped) = diagonal(ctx, &mut circuit, &position, &self.kinetic_phases())?;
        step.rotations += count;
        step.dropped += dropped;
        Fourier::new(n, true)?.emit(ctx, &mut circuit, &position)?;
        self.potential(ctx, &mut circuit, half, &mut step)?;
        step.circuit = circuit;
        Ok(step)
    }

    /// `e^{−iτV}` on the circuit.
    fn potential(&self, ctx: &Ctx, circuit: &mut Circuit, tau: f64, step: &mut Step) -> Result<()> {
        let n = self.grid.qubits;
        match &self.surfaces {
            Surfaces::Single(v) => {
                let phases: Vec<f64> = v.iter().map(|value| value * tau).collect();
                let qubits: Vec<usize> = (0..n).collect();
                push(ctx, circuit, &qubits, &phases, step)
            }
            Surfaces::Coupled {
                lower,
                upper,
                coupling,
            } => {
                let qubits: Vec<usize> = (0..=n).collect();
                let points = self.grid.points();
                let mut angle = Vec::with_capacity(points);
                let mut middle = vec![0.0; 2 * points];
                for j in 0..points {
                    let a = 0.5 * (lower[j] + upper[j]);
                    let b = 0.5 * (lower[j] - upper[j]);
                    let c = coupling[j];
                    let r = b.hypot(c);
                    angle.push(c.atan2(b));
                    middle[j] = tau * (a + r);
                    middle[j + points] = tau * (a - r);
                }
                multiplexed_ry(ctx, circuit, &qubits, &angle, -1.0, step)?;
                push(ctx, circuit, &qubits, &middle, step)?;
                multiplexed_ry(ctx, circuit, &qubits, &angle, 1.0, step)
            }
        }
    }

    /// One classical split-operator step on `state`, laid out as the
    /// register: index `j`, or `j + N·e` with two surfaces.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a state of the wrong length; the FFT's
    /// refusals; [`QError::Cancelled`].
    pub fn classical_step(&self, ctx: &Ctx, state: &mut [Complex]) -> Result<()> {
        let points = self.grid.points();
        let components = if self.coupled() { 2 } else { 1 };
        if state.len() != points * components {
            return Err(invalid(
                "nuclear.state",
                format!(
                    "expected {} amplitudes, got {}",
                    points * components,
                    state.len()
                ),
            ));
        }
        ctx.check_cancelled()?;
        let half = 0.5 * self.time_step;
        self.classical_potential(state, half);
        let plan = Plan::new([points, 1, 1])?;
        let kinetic = self.kinetic_phases();
        for component in state.chunks_exact_mut(points) {
            let input: Vec<[f64; 2]> = component.iter().map(|z| [z.re, z.im]).collect();
            let forward = plan.transform(ctx, &input, Direction::Forward)?;
            let shifted: Vec<[f64; 2]> = forward
                .values()
                .iter()
                .zip(&kinetic)
                .map(|(v, phase)| {
                    let z = Complex::new(v[0], v[1]) * cis(-phase);
                    [z.re, z.im]
                })
                .collect();
            let back = plan.transform(ctx, &shifted, Direction::Inverse)?;
            for (out, v) in component.iter_mut().zip(back.values()) {
                *out = Complex::new(v[0], v[1]);
            }
        }
        self.classical_potential(state, half);
        Ok(())
    }

    fn classical_potential(&self, state: &mut [Complex], tau: f64) {
        match &self.surfaces {
            Surfaces::Single(v) => {
                for (amplitude, value) in state.iter_mut().zip(v) {
                    *amplitude = *amplitude * cis(-value * tau);
                }
            }
            Surfaces::Coupled {
                lower,
                upper,
                coupling,
            } => {
                let points = self.grid.points();
                let (first, second) = state.split_at_mut(points);
                for j in 0..points {
                    let a = 0.5 * (lower[j] + upper[j]);
                    let b = 0.5 * (lower[j] - upper[j]);
                    let c = coupling[j];
                    let r = b.hypot(c);
                    let (sin, cos) = (tau * r).sin_cos();
                    let (nz, nx) = if r > 0.0 { (b / r, c / r) } else { (0.0, 0.0) };
                    // e^{−iτa}[cos(τr) − i sin(τr)(n_z Z + n_x X)]
                    let phase = cis(-tau * a);
                    let minus_i_sin = Complex::new(0.0, -sin);
                    let (u, w) = (first[j], second[j]);
                    let top = u.scale(cos) + minus_i_sin * (u.scale(nz) + w.scale(nx));
                    let bottom = w.scale(cos) + minus_i_sin * (u.scale(nx) - w.scale(nz));
                    first[j] = phase * top;
                    second[j] = phase * bottom;
                }
            }
        }
    }
}

/// [`diagonal`], with its rotations and dropped angles added to `step`.
fn push(
    ctx: &Ctx,
    circuit: &mut Circuit,
    qubits: &[usize],
    phases: &[f64],
    step: &mut Step,
) -> Result<()> {
    let (count, dropped) = diagonal(ctx, circuit, qubits, phases)?;
    step.rotations += count;
    step.dropped += dropped;
    Ok(())
}

/// `R_y(sign·θ(x))` on the electronic qubit (the last of `qubits`),
/// multiplexed over the grid: `S H · diag(e^{−i sign θ(x) Z_e/2}) · H S†`.
fn multiplexed_ry(
    ctx: &Ctx,
    circuit: &mut Circuit,
    qubits: &[usize],
    angle: &[f64],
    sign: f64,
    step: &mut Step,
) -> Result<()> {
    let points = angle.len();
    let e = qubits[qubits.len() - 1];
    let mut phases = vec![0.0; 2 * points];
    for (j, theta) in angle.iter().enumerate() {
        phases[j] = 0.5 * sign * theta;
        phases[j + points] = -0.5 * sign * theta;
    }
    circuit.gate(Gate::Sdg, &[e])?;
    circuit.gate(Gate::H, &[e])?;
    push(ctx, circuit, qubits, &phases, step)?;
    circuit.gate(Gate::H, &[e])?;
    circuit.gate(Gate::S, &[e])?;
    Ok(())
}

/// Append the diagonal unitary `diag(e^{−iφ_j})` on `qubits`, `qubits[b]`
/// carrying bit `b` of the index `j`.
///
/// The Walsh–Hadamard transform `θ_S = 2^{-n} Σ_j φ_j (−1)^{|j∧S|}` gives
/// `φ_j = Σ_S θ_S (−1)^{|j∧S|}`, so the unitary is the global phase `−θ_0`
/// and one `exp(−iθ_S Z_S)` per non-empty `S`. Angles at or below
/// [`WALSH_TOLERANCE`] of the largest are skipped. Returns the rotations
/// emitted and the sum of the skipped angles.
///
/// # Errors
/// [`QError::InvalidInput`] when `phases` does not have `2^{qubits.len()}`
/// finite entries or a qubit is outside the circuit; [`QError::Cancelled`].
pub fn diagonal(
    ctx: &Ctx,
    circuit: &mut Circuit,
    qubits: &[usize],
    phases: &[f64],
) -> Result<(u64, f64)> {
    let n = qubits.len();
    if n > 63
        || phases.len() != 1 << n
        || phases.iter().any(|p| !p.is_finite())
        || qubits.iter().any(|q| *q >= circuit.qubits() || *q >= 64)
    {
        return Err(invalid(
            "nuclear.diagonal",
            "a diagonal needs 2^n finite phases for n qubits inside the circuit",
        ));
    }
    ctx.check_cancelled()?;
    // In-place fast Walsh–Hadamard transform, normalised by 2^n.
    let mut theta = phases.to_vec();
    let mut width = 1;
    while width < theta.len() {
        for block in theta.chunks_exact_mut(2 * width) {
            let (low, high) = block.split_at_mut(width);
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        }
        width *= 2;
    }
    let scale = 1.0 / theta.len() as f64;
    for value in &mut theta {
        *value *= scale;
    }
    circuit.add_global_phase(-theta[0])?;
    let largest = theta[1..].iter().fold(0.0_f64, |acc, t| acc.max(t.abs()));
    let floor = WALSH_TOLERANCE * largest;
    let (mut count, mut dropped) = (0_u64, 0.0);
    for (subset, angle) in theta.iter().enumerate().skip(1) {
        if angle.abs() <= floor {
            dropped += angle.abs();
            continue;
        }
        let mut z = 0_u64;
        for (bit, qubit) in qubits.iter().enumerate() {
            if subset >> bit & 1 == 1 {
                z |= 1 << qubit;
            }
        }
        emit(circuit, &PauliString { x: 0, z }, *angle, None)?;
        count += 1;
    }
    Ok((count, dropped))
}

/// `steps` split-operator steps of `propagation` as one circuit.
///
/// # Errors
/// As [`Propagation::step_circuit`], and the gate ceiling for the repetition.
pub fn run(ctx: &Ctx, propagation: &Propagation, steps: u32) -> Result<Lowered> {
    if steps == 0 {
        return Err(invalid("nuclear.steps", "at least one step"));
    }
    let step = propagation.step_circuit(ctx)?;
    let circuit = crate::program::repeat(ctx, &step.circuit, steps)?;
    Ok(Lowered {
        layout: Layout::new(propagation.qubits(), 0, false, 0, 0),
        counts: Counts {
            pauli_rotation: step.rotations,
            fourier: step.fourier,
            ..Counts::default()
        }
        .times(u64::from(steps))?,
        circuit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unitary::apply;

    fn gaussian(grid: Grid, centre: f64, width: f64, momentum: f64) -> Vec<Complex> {
        let mut psi: Vec<Complex> = (0..grid.points())
            .map(|j| {
                let x = grid.position(j) - centre;
                cis(momentum * x).scale((-x * x / (2.0 * width * width)).exp())
            })
            .collect();
        let norm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        for z in &mut psi {
            *z = z.scale(1.0 / norm);
        }
        psi
    }

    fn max_difference(a: &[Complex], b: &[Complex]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0, |acc, (x, y)| acc.max((*x - *y).abs()))
    }

    #[test]
    fn a_walsh_diagonal_is_the_diagonal_it_was_given() {
        let ctx = Ctx::new();
        let phases: Vec<f64> = (0..16)
            .map(|j| (f64::from(j) * 0.7).sin() * 3.0 + 0.2)
            .collect();
        let mut circuit = Circuit::new(5, 0).unwrap();
        let (count, _) = diagonal(&ctx, &mut circuit, &[4, 0, 2, 1], &phases).unwrap();
        assert_eq!(count, 15);
        for basis in 0..32_usize {
            let mut state = vec![Complex::ZERO; 32];
            state[basis] = Complex::ONE;
            apply(&ctx, &circuit, &mut state).unwrap();
            let j =
                (basis >> 4 & 1) | (basis & 1) << 1 | (basis >> 2 & 1) << 2 | (basis >> 1 & 1) << 3;
            let expected = cis(-phases[j]);
            assert!((state[basis] - expected).abs() < 1e-13, "{basis}");
        }
    }

    /// The circuit and the FFT split-operator step agree to rounding, for one
    /// surface over ten steps.
    #[test]
    fn the_circuit_is_the_classical_split_operator_step_on_one_surface() {
        let ctx = Ctx::new();
        let grid = Grid {
            qubits: 6,
            start: -6.0,
            spacing: 12.0 / 64.0,
        };
        // A double well, in units where the mass is one.
        let v: Vec<f64> = (0..64)
            .map(|j| {
                let x = grid.position(j);
                0.05 * (x * x - 4.0).powi(2)
            })
            .collect();
        let propagation = Propagation::new(grid, 1.0, Surfaces::Single(v), 0.05).unwrap();
        let step = propagation.step_circuit(&ctx).unwrap();
        // The kinetic energy is quadratic in the momentum bits.
        assert!(step.rotations <= 63 * 2 + 6 * 7 / 2, "{}", step.rotations);
        let mut classical = gaussian(grid, -2.0, 0.6, 1.0);
        let mut quantum = classical.clone();
        for _ in 0..10 {
            propagation.classical_step(&ctx, &mut classical).unwrap();
            apply(&ctx, &step.circuit, &mut quantum).unwrap();
        }
        let gap = max_difference(&classical, &quantum);
        assert!(gap < 1e-10, "{gap:.3e}");
    }

    /// A harmonic oscillator brings a displaced Gaussian back after one
    /// period, which pins the kinetic factor's scale and sign.
    #[test]
    fn a_harmonic_period_returns_the_packet() {
        let ctx = Ctx::new();
        let grid = Grid {
            qubits: 7,
            start: -8.0,
            spacing: 16.0 / 128.0,
        };
        let (mass, omega) = (2.0, 1.5);
        let v: Vec<f64> = (0..128)
            .map(|j| 0.5 * mass * omega * omega * grid.position(j).powi(2))
            .collect();
        let period = 2.0 * std::f64::consts::PI / omega;
        let steps = 400;
        let propagation =
            Propagation::new(grid, mass, Surfaces::Single(v), period / f64::from(steps)).unwrap();
        // The oscillator's own width, displaced by 1.5.
        let width = 1.0 / (mass * omega).sqrt();
        let start = gaussian(grid, 1.5, width, 0.0);
        let mut psi = start.clone();
        for _ in 0..steps {
            propagation.classical_step(&ctx, &mut psi).unwrap();
        }
        let overlap = psi
            .iter()
            .zip(&start)
            .fold(Complex::ZERO, |acc, (a, b)| acc + b.conj() * *a);
        assert!(overlap.abs() > 0.9999, "{}", overlap.abs());
        // Half a period puts it on the other side.
        let mut half = start;
        for _ in 0..steps / 2 {
            propagation.classical_step(&ctx, &mut half).unwrap();
        }
        let mean: f64 = half
            .iter()
            .enumerate()
            .map(|(j, z)| grid.position(j) * z.norm_sqr())
            .sum();
        assert!((mean + 1.5).abs() < 1e-3, "{mean}");
    }

    /// Two coupled surfaces: the circuit agrees with the per-point 2×2
    /// exponential and FFT step, and population is transferred.
    #[test]
    fn the_coupled_circuit_is_the_classical_two_surface_step() {
        let ctx = Ctx::new();
        let grid = Grid {
            qubits: 5,
            start: -8.0,
            spacing: 0.5,
        };
        let lower: Vec<f64> = (0..32).map(|j| 0.02 * grid.position(j).tanh()).collect();
        let upper: Vec<f64> = lower.iter().map(|v| -v).collect();
        let coupling: Vec<f64> = (0..32)
            .map(|j| 0.01 * (-grid.position(j).powi(2)).exp())
            .collect();
        let propagation = Propagation::new(
            grid,
            50.0,
            Surfaces::Coupled {
                lower,
                upper,
                coupling,
            },
            2.0,
        )
        .unwrap();
        assert_eq!(propagation.qubits(), 6);
        let step = propagation.step_circuit(&ctx).unwrap();
        let mut classical = gaussian(grid, -3.0, 1.0, 2.0);
        classical.extend(std::iter::repeat_n(Complex::ZERO, 32));
        let mut quantum = classical.clone();
        for _ in 0..8 {
            propagation.classical_step(&ctx, &mut classical).unwrap();
            apply(&ctx, &step.circuit, &mut quantum).unwrap();
        }
        let gap = max_difference(&classical, &quantum);
        assert!(gap < 1e-10, "{gap:.3e}");
        let upper_population: f64 = classical[32..].iter().map(|z| z.norm_sqr()).sum();
        assert!(upper_population > 1e-4, "{upper_population}");
        let norm: f64 = classical.iter().map(|z| z.norm_sqr()).sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn malformed_propagations_are_refused() {
        let grid = Grid {
            qubits: 3,
            start: 0.0,
            spacing: 1.0,
        };
        let v = vec![0.0; 8];
        assert!(Propagation::new(grid, 1.0, Surfaces::Single(vec![0.0; 7]), 0.1).is_err());
        assert!(Propagation::new(grid, 0.0, Surfaces::Single(v.clone()), 0.1).is_err());
        assert!(Propagation::new(grid, 1.0, Surfaces::Single(v.clone()), -0.1).is_err());
        let bad = Grid { qubits: 0, ..grid };
        assert!(Propagation::new(bad, 1.0, Surfaces::Single(vec![0.0]), 0.1).is_err());
        let p = Propagation::new(grid, 1.0, Surfaces::Single(v), 0.1).unwrap();
        assert!(run(&Ctx::new(), &p, 0).is_err());
        let lowered = run(&Ctx::new(), &p, 3).unwrap();
        assert_eq!(lowered.counts.fourier, 6);
    }
}
