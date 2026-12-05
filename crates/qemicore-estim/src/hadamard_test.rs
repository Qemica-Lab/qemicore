//! The Hadamard test: `⟨ψ|V|ψ⟩` from one ancilla.
//!
//! # The circuit
//!
//! With the ancilla in `|+⟩` and `V` applied to the system when the ancilla
//! is `1`, the register holds `(|0⟩|ψ⟩ + |1⟩V|ψ⟩)/√2`, and
//!
//! ```text
//! ⟨X_ancilla⟩ = Re ⟨ψ|V|ψ⟩        measured after  H
//! ⟨Y_ancilla⟩ = Im ⟨ψ|V|ψ⟩        measured after  S†, H
//! ```
//!
//! One shot of either circuit reads `+1` (ancilla `0`) or `−1` (ancilla `1`),
//! so the mean of `N` shots is unbiased with variance `(1 − μ²)/N`. The two
//! quadratures are separate circuits with separate shots.
//!
//! # What `V` is
//!
//! Every algorithm above this module reads powers of one fixed unitary `U`,
//! the [`Unitary`]:
//!
//! - `Exact` — `U = e^{-iH·time}` applied by exact diagonalisation
//!   ([`crate::exact`]). An **oracle**: there is no circuit, the ancilla's
//!   outcome distribution is computed from the exact overlap, and what it
//!   is for is validation and the study of an algorithm apart from
//!   product-formula error.
//! - `Trotter` — the product formula of `qemicore_qir::trotter` for
//!   `e^{-iH·time}`, in its native controlled form. A circuit, every gate
//!   of which is applied. Powers repeat the same step, so `⟨ψ|U^m|ψ⟩` is exactly
//!   `Σ_k p_k e^{-imθ_k}` for the eigenphases `θ_k` of the *formula*: an
//!   algorithm run on it estimates the formula's effective Hamiltonian, and
//!   the distance to `H` is a separate, labelled term
//!   ([`Engine::trotter_term`], [`Output::trotter_deviation`]).
//! - `Walk` — the qubitization walk operator `W` of `qemicore_qir::walk`,
//!   controlled, with the selection register prepared in `|L⟩`. Then
//!   `⟨L,ψ|W^k|L,ψ⟩ = ⟨ψ|T_k(H/λ)|ψ⟩`, the Chebyshev moment, with no
//!   product-formula error.
//!
//! and `V` is a [`Word`] in it: `V = (U†)^back · P · U^power` with an optional
//! Pauli string `P` on the system, so that
//! `⟨ψ|V|ψ⟩ = ⟨U^back ψ|P|U^power ψ⟩` — the matrix elements a Krylov method
//! needs. The depth of a word is `power + back` controlled applications.
//!
//! # How a circuit's expectation value is computed
//!
//! The right-hand side of that identity is what [`Engine::amplitude`]
//! evaluates for a circuit unitary: the base unitary is lowered once more
//! without its control, its gates are applied to the system (and the
//! unitary's own registers) with no ancilla, and the states `U^m|ψ⟩` so
//! reached are kept and shared by every word — `d` states for a Krylov space
//! of `d` vectors whatever the number of strings, and each state of a power
//! series from the one before. Every gate of the product formula or of the
//! walk is still applied; what is not repeated is the ancilla, the control
//! on every gate, and the run from `|ψ⟩` for every word and every string.
//! Until 2026-12-03 each word was the test's own circuit simulated from the
//! start — 62 s for a three-vector Krylov space of twelve qubits, 353 s for a
//! robust phase estimation of them — and that route stays as
//! [`Engine::simulated_amplitude`], which the other agrees with to rounding
//! and not to the bit (`tests/hadamard_test.rs`).
//!
//! # Sampling
//!
//! In circuit mode the ancilla's probability of reading `1` is
//! `(1 − μ)/2` for the quadrature `μ` of that expectation value, and `shots`
//! outcomes are drawn from it with the seeded generator; the other qubits
//! are not measured. In oracle mode the
//! same draw is made from the exact probability. Every measurement has its
//! own stream ([`crate::measure::derive_seed`]), so results do not depend on
//! the order in which measurements are made.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString};
use qemicore_qir::block_encoding::LcuBlockEncoding;
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::program::Role;
use qemicore_qir::trotter::{Options as TrotterOptions, ProductFormula};
use qemicore_qir::unitary;
use qemicore_qir::walk::QubitizationWalk;
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Statevector};
use qemicore_tensor::workspace::Reservation;

use crate::exact::{Level, MAX_EXACT_QUBITS, Spectrum, phase};
use crate::measure::{MAX_QUBITS, check_shots, copy_bytes, derive_seed};
use crate::solver::{Cost, System, TrotterTerm};

/// Most controlled applications of the base unitary in one circuit.
pub const MAX_DEPTH: u64 = 1 << 20;

/// Most instructions of a circuit [`Engine::circuit`] writes out.
pub const MAX_CIRCUIT_INSTRUCTIONS: u64 = 1 << 22;

/// Stream label of the real-quadrature shots.
const STREAM_REAL: u64 = 0x4841_4452;
/// Stream label of the imaginary-quadrature shots.
const STREAM_IMAGINARY: u64 = 0x4841_4449;

/// The base unitary whose powers are tested.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unitary {
    /// `e^{-iH·time}` by exact diagonalisation: an oracle, not a circuit.
    Exact {
        /// Evolution time of one application.
        time: f64,
    },
    /// The product formula for `e^{-iH·time}`: `steps` steps of `order`.
    Trotter {
        /// Evolution time of one application.
        time: f64,
        /// Order of the formula, as `qemicore_qir::trotter` takes it.
        order: u32,
        /// Steps one application is divided into.
        steps: u32,
    },
    /// The qubitization walk operator of the Hamiltonian.
    Walk,
}

impl Unitary {
    /// Evolution time of one application; zero for the walk.
    #[must_use]
    pub const fn time(&self) -> f64 {
        match self {
            Self::Exact { time } | Self::Trotter { time, .. } => *time,
            Self::Walk => 0.0,
        }
    }
}

/// How `e^{-iHτ}` is realised when an algorithm chooses the time `τ` itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Evolution {
    /// Exact evolution: the oracle.
    Exact,
    /// A product formula of `order` with `steps` steps per application.
    Trotter {
        /// Order of the formula.
        order: u32,
        /// Steps per application.
        steps: u32,
    },
}

impl Evolution {
    /// The base unitary for an evolution time `time`.
    #[must_use]
    pub const fn at(self, time: f64) -> Unitary {
        match self {
            Self::Exact => Unitary::Exact { time },
            Self::Trotter { order, steps } => Unitary::Trotter { time, order, steps },
        }
    }
}

/// `(U†)^back · P · U^power`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Word {
    /// Applications of `U`, made first.
    pub power: u64,
    /// A Pauli string on the system qubits, applied between the two runs.
    pub pauli: Option<PauliString>,
    /// Applications of `U†`, made last.
    pub back: u64,
}

impl Word {
    /// `U^power`.
    #[must_use]
    pub const fn power(power: u64) -> Self {
        Self {
            power,
            pauli: None,
            back: 0,
        }
    }

    /// Controlled applications of the base unitary in the word's circuit.
    #[must_use]
    pub const fn depth(&self) -> u64 {
        self.power.saturating_add(self.back)
    }
}

/// Which part of `⟨ψ|V|ψ⟩` one circuit of the test reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quadrature {
    /// `Re ⟨ψ|V|ψ⟩`: the ancilla is measured after `H`.
    Real,
    /// `Im ⟨ψ|V|ψ⟩`: the ancilla is measured after `S†`, `H`.
    Imaginary,
}

/// How the ancilla is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readout {
    /// The expectation value itself: the limit of infinitely many shots.
    Analytic,
    /// `shots` shots of each quadrature.
    Sampled {
        /// Shots per quadrature.
        shots: usize,
    },
}

/// How to run one test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Analytic expectation or sampled shots.
    pub readout: Readout,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            readout: Readout::Analytic,
            seed: None,
        }
    }
}

/// The mean of sampled shots of both quadratures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// `mean(Re shots) + i·mean(Im shots)`.
    pub value: Complex,
    /// Plug-in standard errors `√((1 − mean²)/shots)` of the two means.
    pub standard_error: [f64; 2],
}

/// What one Hadamard test returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Output {
    /// The estimate of `⟨ψ|V|ψ⟩`: the sample mean, or the analytic value.
    pub value: Complex,
    /// The expectation the two circuits have, without shot noise.
    pub analytic: Complex,
    /// Standard errors of the real and imaginary parts; zero when analytic.
    pub standard_error: [f64; 2],
    /// Exact variance of one shot of each quadrature, `1 − μ²`.
    pub single_shot_variance: [f64; 2],
    /// For a product formula on a system that carries its spectrum:
    /// `|⟨ψ|V|ψ⟩_formula − ⟨ψ|V|ψ⟩_exact|`, measured. `None` otherwise.
    pub trotter_deviation: Option<f64>,
    /// Depth and repetitions of the two circuits.
    pub cost: Cost,
}

/// The exact-evolution side of an engine.
#[derive(Debug, Clone)]
struct Oracle<'a> {
    spectrum: &'a Spectrum,
    levels: Vec<Level>,
    time: f64,
    /// `U^m|ψ⟩` for the powers already asked for: a Krylov matrix reads the
    /// same few powers under every string of the Hamiltonian, and each is
    /// two dense products with the eigenvectors. A kept state is the one the
    /// product returned, so a word's amplitude is the same bits kept or not.
    evolved: Arc<Mutex<BTreeMap<u64, Arc<Vec<Complex>>>>>,
}

/// Most powers of the exact evolution an engine keeps the state of: one more
/// than the largest Krylov dimension.
const ORACLE_KEPT_STATES: usize = 65;

/// Most bytes of kept states, whatever their number.
const ORACLE_KEPT_BYTES: usize = 64 << 20;

/// The circuit side of an engine.
#[derive(Debug, Clone)]
struct Gates {
    ancilla: usize,
    /// What prepares the registers of the unitary before the test: the
    /// selection register of a walk operator.
    prefix: Option<Circuit>,
    step: Circuit,
    inverse: Circuit,
    initial: Statevector,
    /// The same unitary without its control, and the states it has reached.
    plain: Plain,
}

/// The base unitary lowered without a control, on the registers it needs
/// and no ancilla, with the powers of it already applied to the start.
///
/// `⟨ψ|(U†)^back P U^power|ψ⟩ = ⟨U^back ψ|P|U^power ψ⟩`, so a word needs the
/// two states and a product, and the states are shared by every word: a
/// Krylov matrix reads `d` of them under every string of the Hamiltonian,
/// and a power series each from the one before.
#[derive(Debug, Clone)]
struct Plain {
    step: Circuit,
    /// `U^0`: the system's state, the unitary's own registers prepared.
    start: Arc<Statevector>,
    kept: Arc<Mutex<Reached>>,
}

/// What [`Plain`] has computed.
#[derive(Debug, Default)]
struct Reached {
    /// `U^m` of the start for small `m`, as many as [`ORACLE_KEPT_BYTES`]
    /// and [`ORACLE_KEPT_STATES`] allow.
    low: BTreeMap<u64, Arc<Statevector>>,
    /// The last state reached beyond those, and its power: a series of
    /// growing powers continues from it.
    last: Option<(u64, Arc<Statevector>)>,
}

/// One base unitary on one system, ready to be tested many times.
#[derive(Debug, Clone)]
pub struct Engine<'a> {
    system: &'a System,
    unitary: Unitary,
    oracle: Option<Oracle<'a>>,
    gates: Option<Gates>,
    normalisation: Option<f64>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn simulate(ctx: &Ctx, state: Statevector, circuit: &Circuit) -> Result<Statevector> {
    let options = statevector::Options {
        seed: Some(0),
        ..statevector::Options::default()
    };
    Ok(statevector::evolve(ctx, state, circuit, &options)?.state)
}

/// `P|v⟩` for a Pauli string, by its action on basis states.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the target index came from a usize index and the x mask fits it"
)]
fn apply_string(string: &PauliString, vector: &[Complex]) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; vector.len()];
    for (bits, amplitude) in vector.iter().enumerate() {
        let (factor, target) = string.apply_basis(bits as u64);
        out[target as usize] += factor * *amplitude;
    }
    out
}

fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
}

impl Oracle<'_> {
    fn amplitude(&self, state: &[Complex], word: &Word) -> Result<Complex> {
        let Some(string) = word.pauli else {
            let net = word.power as f64 - word.back as f64;
            return Ok(self.levels.iter().fold(Complex::ZERO, |acc, level| {
                acc + phase(-level.energy * net * self.time).scale(level.weight)
            }));
        };
        let right = self.evolved(state, word.power)?;
        let left = self.evolved(state, word.back)?;
        Ok(inner(&left, &apply_string(&string, &right)))
    }

    /// `U^power|ψ⟩`, from the kept states or computed and kept.
    fn evolved(&self, state: &[Complex], power: u64) -> Result<Arc<Vec<Complex>>> {
        let kept = |cache: &BTreeMap<u64, Arc<Vec<Complex>>>| cache.get(&power).map(Arc::clone);
        if let Some(found) = kept(&self.evolved.lock().unwrap_or_else(PoisonError::into_inner)) {
            return Ok(found);
        }
        let computed = Arc::new(self.spectrum.evolve(state, power as f64 * self.time)?);
        let room = (ORACLE_KEPT_BYTES / (16 * state.len().max(1))).clamp(2, ORACLE_KEPT_STATES);
        let mut cache = self.evolved.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() < room {
            cache.insert(power, Arc::clone(&computed));
        }
        Ok(computed)
    }
}

impl Plain {
    /// `U^power` of the start.
    fn reach(&self, ctx: &Ctx, power: u64) -> Result<Arc<Statevector>> {
        if power == 0 {
            return Ok(Arc::clone(&self.start));
        }
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = kept.low.get(&power) {
            return Ok(Arc::clone(found));
        }
        if let Some((at, found)) = &kept.last
            && *at == power
        {
            return Ok(Arc::clone(found));
        }
        // The nearest state at or below the power: a kept low one, or the
        // last one reached.
        let (mut at, mut state) = kept
            .low
            .range(..power)
            .next_back()
            .map_or((0, Arc::clone(&self.start)), |(m, s)| (*m, Arc::clone(s)));
        if let Some((last, found)) = &kept.last
            && *last > at
            && *last < power
        {
            (at, state) = (*last, Arc::clone(found));
        }
        let each = copy_bytes(self.start.qubits());
        let room = usize::try_from(ORACLE_KEPT_BYTES as u64 / each.max(1))
            .unwrap_or(usize::MAX)
            .clamp(2, ORACLE_KEPT_STATES);
        let mut current = (*state).clone();
        drop(state);
        while at < power {
            ctx.check_cancelled()?;
            current = simulate(ctx, current, &self.step)?;
            at += 1;
            if at < power && at <= ORACLE_KEPT_STATES as u64 && kept.low.len() < room {
                kept.low.insert(at, Arc::new(current.clone()));
            }
        }
        let reached = Arc::new(current);
        if power <= ORACLE_KEPT_STATES as u64 && kept.low.len() < room {
            kept.low.insert(power, Arc::clone(&reached));
        } else {
            kept.last = Some((power, Arc::clone(&reached)));
        }
        Ok(reached)
    }

    /// `⟨U^back ψ|P|U^power ψ⟩`.
    fn amplitude(&self, ctx: &Ctx, word: &Word) -> Result<Complex> {
        let _memory = Reservation::new(ctx, 3 * copy_bytes(self.start.qubits()))?;
        let right = self.reach(ctx, word.power)?;
        let left = self.reach(ctx, word.back)?;
        let Some(string) = word.pauli else {
            return left.inner(&right);
        };
        let mut applied = (*right).clone();
        let mut bits = string.x | string.z;
        while bits != 0 {
            let q = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let gate = match string.at(q) {
                Pauli::X => Gate::X,
                Pauli::Y => Gate::Y,
                Pauli::Z | Pauli::I => Gate::Z,
            };
            applied.apply_gate(gate, &[q])?;
        }
        left.inner(&applied)
    }
}

impl Gates {
    fn quadratures(&self, state: &Statevector) -> Result<Complex> {
        let mut real = state.clone();
        real.apply_gate(Gate::H, &[self.ancilla])?;
        let mut imaginary = state.clone();
        imaginary.apply_gate(Gate::Sdg, &[self.ancilla])?;
        imaginary.apply_gate(Gate::H, &[self.ancilla])?;
        Ok(Complex::new(
            2.0f64.mul_add(-real.probability_one(self.ancilla)?, 1.0),
            2.0f64.mul_add(-imaginary.probability_one(self.ancilla)?, 1.0),
        ))
    }

    /// The two ancilla quadratures of the test's circuit, every gate of it
    /// applied: what [`Plain::amplitude`] is held to.
    fn simulated(&self, ctx: &Ctx, word: &Word) -> Result<Complex> {
        let _memory = Reservation::new(ctx, 3 * copy_bytes(self.initial.qubits()))?;
        let mut state = self.initial.clone();
        for _ in 0..word.power {
            state = simulate(ctx, state, &self.step)?;
        }
        if let Some(string) = word.pauli {
            let mut bits = string.x | string.z;
            while bits != 0 {
                let q = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let gate = match string.at(q) {
                    Pauli::X => Gate::Cx,
                    Pauli::Y => Gate::Cy,
                    Pauli::Z | Pauli::I => Gate::Cz,
                };
                state.apply_gate(gate, &[self.ancilla, q])?;
            }
        }
        for _ in 0..word.back {
            state = simulate(ctx, state, &self.inverse)?;
        }
        self.quadratures(&state)
    }
}

impl<'a> Engine<'a> {
    /// Prepare `unitary` on `system`: diagonalise nothing new, lower the
    /// controlled step once, and build the register the tests start from.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a time that is not finite or is zero, or
    /// what `qemicore_qir::trotter` and `qemicore_qir::block_encoding`
    /// refuse; [`QError::Unsupported`] for the exact unitary on a system
    /// without its spectrum, or a circuit register above [`MAX_QUBITS`];
    /// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn new(ctx: &Ctx, system: &'a System, unitary: Unitary) -> Result<Self> {
        ctx.check_cancelled()?;
        if !matches!(unitary, Unitary::Walk) {
            let time = unitary.time();
            if !time.is_finite() || time == 0.0 {
                return Err(invalid(
                    "hadamard_test.time",
                    format!("an evolution time of {time} gives no signal"),
                ));
            }
        }
        let amplitudes = system.state().amplitudes();
        let oracle = match (unitary, system.spectrum()) {
            (Unitary::Exact { time }, _) => {
                let spectrum = system.require_spectrum("the exact-evolution oracle")?;
                Some(Oracle {
                    spectrum,
                    levels: spectrum.levels(amplitudes)?,
                    time,
                    evolved: Arc::default(),
                })
            }
            (Unitary::Trotter { time, .. }, Some(spectrum)) => Some(Oracle {
                spectrum,
                levels: spectrum.levels(amplitudes)?,
                time,
                evolved: Arc::default(),
            }),
            _ => None,
        };
        let mut normalisation = None;
        let gates = match unitary {
            Unitary::Exact { .. } => None,
            Unitary::Trotter { time, order, steps } => {
                let formula = ProductFormula::new(
                    system.hamiltonian(),
                    time,
                    TrotterOptions { order, steps },
                )?;
                let step = formula.lower(ctx, true)?;
                let ancilla = system.qubits();
                let plain = Plain {
                    step: formula.lower(ctx, false)?,
                    start: Arc::new(system.state().clone()),
                    kept: Arc::default(),
                };
                Some(Self::gates(ctx, system, step, ancilla, None, plain)?)
            }
            Unitary::Walk => {
                let walk = QubitizationWalk::new(LcuBlockEncoding::new(system.hamiltonian())?);
                normalisation = Some(walk.encoding().normalisation());
                let layout = walk.layout(true);
                let step = walk.lower(ctx, true)?;
                let ancilla = layout.control().ok_or_else(|| QError::Internal {
                    location: "qemicore_estim::hadamard_test".into(),
                    message: "a controlled walk has no control qubit".into(),
                })?;
                let selection = layout.qubits_of(Role::Selection);
                let mut prefix = Circuit::new(layout.qubits(), 0)?;
                walk.encoding()
                    .prepare()
                    .emit(ctx, &mut prefix, &selection, false)?;
                // The walk without its control: its own layout, the
                // selection register prepared in it the same way.
                let bare = walk.layout(false);
                let mut prepared = Circuit::new(bare.qubits(), 0)?;
                walk.encoding().prepare().emit(
                    ctx,
                    &mut prepared,
                    &bare.qubits_of(Role::Selection),
                    false,
                )?;
                let plain = Plain {
                    step: walk.lower(ctx, false)?,
                    start: Arc::new(simulate(
                        ctx,
                        Self::padded(ctx, system, bare.qubits())?,
                        &prepared,
                    )?),
                    kept: Arc::default(),
                };
                Some(Self::gates(
                    ctx,
                    system,
                    step,
                    ancilla,
                    Some(&prefix),
                    plain,
                )?)
            }
        };
        Ok(Self {
            system,
            unitary,
            oracle,
            gates,
            normalisation,
        })
    }

    /// The system's state on a register of `register` qubits, the others
    /// zero.
    fn padded(ctx: &Ctx, system: &System, register: usize) -> Result<Statevector> {
        let _memory = Reservation::new(ctx, copy_bytes(register))?;
        let mut padded = vec![Complex::ZERO; 1usize << register];
        let amplitudes = system.state().amplitudes();
        padded[..amplitudes.len()].copy_from_slice(amplitudes);
        Statevector::from_amplitudes(register, padded)
    }

    fn gates(
        ctx: &Ctx,
        system: &System,
        step: Circuit,
        ancilla: usize,
        prefix: Option<&Circuit>,
        plain: Plain,
    ) -> Result<Gates> {
        let register = step.qubits();
        if register > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a Hadamard test on a register of {register} qubits"),
                hint: Some(format!(
                    "the system, the ancilla and the registers of the unitary must fit \
                     {MAX_QUBITS} qubits"
                )),
            });
        }
        let _memory = Reservation::new(ctx, 2 * copy_bytes(register))?;
        let mut padded = vec![Complex::ZERO; 1usize << register];
        let amplitudes = system.state().amplitudes();
        padded[..amplitudes.len()].copy_from_slice(amplitudes);
        let mut initial = Statevector::from_amplitudes(register, padded)?;
        if let Some(prefix) = prefix {
            initial = simulate(ctx, initial, prefix)?;
        }
        initial.apply_gate(Gate::H, &[ancilla])?;
        let inverse = step.adjoint()?;
        Ok(Gates {
            ancilla,
            prefix: prefix.cloned(),
            step,
            inverse,
            initial,
            plain,
        })
    }

    /// The base unitary.
    #[must_use]
    pub const fn unitary(&self) -> Unitary {
        self.unitary
    }

    /// The system the engine tests.
    #[must_use]
    pub const fn system(&self) -> &System {
        self.system
    }

    /// The normalisation `λ` of the walk operator's block encoding; `None`
    /// for an evolution.
    #[must_use]
    pub const fn normalisation(&self) -> Option<f64> {
        self.normalisation
    }

    /// Whether the base unitary commutes with the Hamiltonian, so that
    /// `⟨U^j ψ|H|U^k ψ⟩` depends on `k − j` alone. True of the exact
    /// evolution only: a product formula's effective Hamiltonian is not
    /// `H`, and the walk acts on a larger register.
    #[must_use]
    pub const fn commutes_with_hamiltonian(&self) -> bool {
        matches!(self.unitary, Unitary::Exact { .. })
    }

    /// Qubits of the simulated register: the system, the ancilla and the
    /// registers of the unitary. `None` for the oracle, which has no circuit.
    #[must_use]
    pub fn register(&self) -> Option<usize> {
        self.gates.as_ref().map(|g| g.initial.qubits())
    }

    fn check(&self, word: &Word) -> Result<()> {
        if word.depth() > MAX_DEPTH {
            return Err(QError::Unsupported {
                what: format!(
                    "a Hadamard test of {} controlled applications",
                    word.depth()
                ),
                hint: Some(format!("one circuit holds at most {MAX_DEPTH}")),
            });
        }
        if let Some(string) = word.pauli {
            let qubits = self.system.qubits();
            if qubits < 64 && (string.x | string.z) >> qubits != 0 {
                return Err(invalid(
                    "hadamard_test.pauli",
                    format!("the string acts outside the {qubits} system qubits"),
                ));
            }
        }
        Ok(())
    }

    /// The circuit of one quadrature of the test of `word`, as the engine
    /// simulates it, with the measurement of the ancilla into classical bit
    /// zero that the simulation replaces by a probability.
    ///
    /// The circuit is on [`Self::register`] qubits and **does not prepare the
    /// system**: it is to be run on a register whose system qubits (the
    /// first [`System::qubits`]) hold `|ψ⟩` and whose other qubits are zero.
    /// In order: the preparation of the unitary's own registers (the
    /// selection register of a walk), `H` on the ancilla, `power` controlled
    /// applications of the base unitary, the Pauli string controlled on the
    /// ancilla, `back` applications of the controlled inverse, `S†` for the
    /// imaginary quadrature, `H`, and the measurement. A shot reads `0` for
    /// `+1` and `1` for `−1`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for the exact-evolution oracle, which has no
    /// circuit, above [`MAX_DEPTH`], and for a circuit of more than
    /// [`MAX_CIRCUIT_INSTRUCTIONS`] instructions; [`QError::InvalidInput`]
    /// for a Pauli string outside the system.
    pub fn circuit(&self, word: &Word, quadrature: Quadrature) -> Result<Circuit> {
        self.check(word)?;
        let gates = self.gates.as_ref().ok_or_else(|| QError::Unsupported {
            what: "the circuit of a Hadamard test on the exact-evolution oracle".into(),
            hint: Some(
                "exact evolution is applied by diagonalisation and has no circuit; a product \
                 formula or the walk operator has one"
                    .into(),
            ),
        })?;
        let length = |circuit: &Circuit| circuit.len() as u64;
        let instructions = gates
            .prefix
            .as_ref()
            .map_or(0, length)
            .saturating_add(word.power.saturating_mul(length(&gates.step)))
            .saturating_add(word.back.saturating_mul(length(&gates.inverse)))
            .saturating_add(self.system.qubits() as u64 + 4);
        if instructions > MAX_CIRCUIT_INSTRUCTIONS {
            return Err(QError::Unsupported {
                what: format!("a Hadamard-test circuit of about {instructions} instructions"),
                hint: Some(format!(
                    "at most {MAX_CIRCUIT_INSTRUCTIONS} are written out; one application of \
                     the base unitary is {} instructions, and a deeper word repeats it",
                    gates.step.len()
                )),
            });
        }
        let mut circuit = Circuit::new(gates.initial.qubits(), 1)?;
        if let Some(prefix) = &gates.prefix {
            circuit.append(prefix)?;
        }
        circuit.gate(Gate::H, &[gates.ancilla])?;
        for _ in 0..word.power {
            circuit.append(&gates.step)?;
        }
        if let Some(string) = word.pauli {
            let mut bits = string.x | string.z;
            while bits != 0 {
                let q = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let gate = match string.at(q) {
                    Pauli::X => Gate::Cx,
                    Pauli::Y => Gate::Cy,
                    Pauli::Z | Pauli::I => Gate::Cz,
                };
                circuit.gate(gate, &[gates.ancilla, q])?;
            }
        }
        for _ in 0..word.back {
            circuit.append(&gates.inverse)?;
        }
        if quadrature == Quadrature::Imaginary {
            circuit.gate(Gate::Sdg, &[gates.ancilla])?;
        }
        circuit.gate(Gate::H, &[gates.ancilla])?;
        circuit.measure(gates.ancilla, 0)?;
        Ok(circuit)
    }

    /// The ancilla of the test's circuit; `None` for the oracle.
    #[must_use]
    pub fn ancilla(&self) -> Option<usize> {
        self.gates.as_ref().map(|g| g.ancilla)
    }

    /// `⟨ψ|V|ψ⟩` for the word `V`, without shot noise: for a circuit unitary
    /// `⟨U^back ψ|P|U^power ψ⟩` from the states its gates reach, which is
    /// what the ancilla of the test's circuit reads
    /// ([`Self::simulated_amplitude`]); or from the oracle.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_DEPTH`]; [`QError::InvalidInput`]
    /// for a Pauli string outside the system; [`QError::MemoryExceeded`];
    /// [`QError::Cancelled`].
    pub fn amplitude(&self, ctx: &Ctx, word: &Word) -> Result<Complex> {
        ctx.check_cancelled()?;
        self.check(word)?;
        match (&self.gates, &self.oracle) {
            (Some(gates), _) => gates.plain.amplitude(ctx, word),
            (None, Some(oracle)) => oracle.amplitude(self.system.state().amplitudes(), word),
            (None, None) => Err(QError::Internal {
                location: "qemicore_estim::hadamard_test".into(),
                message: "a Hadamard-test engine with neither a circuit nor an oracle".into(),
            }),
        }
    }

    /// `⟨ψ|V|ψ⟩` for the word `V` from the test's own circuit: the two
    /// quadratures of the ancilla after every gate of the controlled circuit
    /// has been applied to the register with the ancilla in it. `None` for
    /// the oracle, which has no circuit.
    ///
    /// [`Self::amplitude`] reads the same number from the states the base
    /// unitary reaches without its control, which every word shares; this is
    /// the circuit a device would run, a word at a time from the start, and
    /// the reference the other is held to (they agree to rounding).
    ///
    /// # Errors
    /// As [`Self::amplitude`].
    pub fn simulated_amplitude(&self, ctx: &Ctx, word: &Word) -> Result<Option<Complex>> {
        ctx.check_cancelled()?;
        self.check(word)?;
        self.gates
            .as_ref()
            .map(|gates| gates.simulated(ctx, word))
            .transpose()
    }

    /// `⟨ψ|U^m|ψ⟩` for `m = 0..=max_power`, each state reached from the one
    /// before.
    ///
    /// # Errors
    /// As [`Self::amplitude`].
    pub fn series(&self, ctx: &Ctx, max_power: u64) -> Result<Vec<Complex>> {
        self.check(&Word::power(max_power))?;
        (0..=max_power)
            .map(|m| self.amplitude(ctx, &Word::power(m)))
            .collect()
    }

    /// What exact evolution gives for the same word: the reference a product
    /// formula is measured against. `None` when the engine has no spectrum
    /// or is the walk.
    ///
    /// # Errors
    /// As [`Self::amplitude`].
    pub fn exact_amplitude(&self, word: &Word) -> Result<Option<Complex>> {
        self.check(word)?;
        self.oracle
            .as_ref()
            .map(|oracle| oracle.amplitude(self.system.state().amplitudes(), word))
            .transpose()
    }

    /// The product-formula error of the base unitary, measured on its
    /// lowered circuit against exact evolution. `None` unless the unitary is
    /// a product formula on a system that carries its spectrum.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn trotter_term(&self, ctx: &Ctx) -> Result<Option<TrotterTerm>> {
        let (Unitary::Trotter { time, order, steps }, Some(oracle)) = (self.unitary, &self.oracle)
        else {
            return Ok(None);
        };
        if self.system.qubits() > MAX_EXACT_QUBITS.min(unitary::MAX_MATRIX_QUBITS) {
            return Ok(None);
        }
        let formula = ProductFormula::new(
            self.system.hamiltonian(),
            time,
            TrotterOptions { order, steps },
        )?;
        let matrix = unitary::matrix(ctx, &formula.lower(ctx, false)?)?;
        let distance = oracle.spectrum.distance_to_evolution(ctx, &matrix, time)?;
        Ok(Some(TrotterTerm::new(distance, time)))
    }

    /// Depth and evolution time of one circuit of `word`.
    #[must_use]
    pub fn depth_and_time(&self, word: &Word) -> (u64, f64) {
        let depth = word.depth();
        (depth, depth as f64 * self.unitary.time().abs())
    }

    /// Account the two circuits of `word`, each run `shots` times.
    pub fn record(&self, cost: &mut Cost, word: &Word, shots: u64) {
        let (depth, time) = self.depth_and_time(word);
        cost.record(depth, time, shots);
        cost.record(depth, time, shots);
    }

    /// The full test of one word.
    ///
    /// # Errors
    /// As [`Self::amplitude`]; [`QError::InvalidInput`] for zero shots and
    /// [`QError::Unsupported`] above [`crate::measure::MAX_SHOTS`].
    pub fn test(&self, ctx: &Ctx, word: &Word, options: &Options) -> Result<Output> {
        let analytic = self.amplitude(ctx, word)?;
        let mut cost = Cost::default();
        let (value, standard_error) = match options.readout {
            Readout::Analytic => {
                self.record(&mut cost, word, 0);
                (analytic, [0.0, 0.0])
            }
            Readout::Sampled { shots } => {
                check_shots(shots)?;
                let seed = options.seed.unwrap_or_else(|| ctx.seed());
                let sample = sample(ctx, analytic, shots, seed, 0)?;
                self.record(&mut cost, word, shots as u64);
                (sample.value, sample.standard_error)
            }
        };
        let trotter_deviation = match self.unitary {
            Unitary::Trotter { .. } => self
                .exact_amplitude(word)?
                .map(|exact| (analytic - exact).abs()),
            _ => None,
        };
        Ok(Output {
            value,
            analytic,
            standard_error,
            single_shot_variance: [
                analytic.re.mul_add(-analytic.re, 1.0).max(0.0),
                analytic.im.mul_add(-analytic.im, 1.0).max(0.0),
            ],
            trotter_deviation,
            cost,
        })
    }
}

/// Number of `1` outcomes among `shots` draws that read `1` with
/// probability `p`.
fn ones(ctx: &Ctx, p: f64, shots: usize, seed: u64) -> Result<usize> {
    let mut rng = SplitMix64::new(seed);
    let mut count = 0;
    for shot in 0..shots {
        if shot % (1 << 16) == 0 {
            ctx.check_cancelled()?;
        }
        if rng.next_f64() < p {
            count += 1;
        }
    }
    Ok(count)
}

/// `shots` shots of one quadrature of expectation `mu`: the mean and its
/// plug-in standard error `√((1 − mean²)/shots)`.
///
/// The ancilla reads `1` with probability `(1 − μ)/2`, clamped to `[0, 1]`
/// against rounding.
fn quadrature(ctx: &Ctx, mu: f64, shots: usize, seed: u64) -> Result<(f64, f64)> {
    check_shots(shots)?;
    if !mu.is_finite() {
        return Err(invalid(
            "hadamard_test.amplitude",
            "the expectation is not finite".into(),
        ));
    }
    let n = shots as f64;
    let p = (0.5 * (1.0 - mu)).clamp(0.0, 1.0);
    let count = ones(ctx, p, shots, seed)?;
    let mean = 2.0f64.mul_add(-(count as f64) / n, 1.0);
    Ok((mean, (mean.mul_add(-mean, 1.0).max(0.0) / n).sqrt()))
}

/// `shots` shots of the real quadrature alone, for a quantity known to be
/// real (a Chebyshev moment): measurement `index` of the run seeded `seed`.
///
/// # Errors
/// As [`sample`].
pub fn sample_real(ctx: &Ctx, mu: f64, shots: usize, seed: u64, index: u64) -> Result<(f64, f64)> {
    quadrature(ctx, mu, shots, derive_seed(seed, STREAM_REAL, index))
}

/// `shots` shots of each quadrature of a test whose expectation is
/// `amplitude`: measurement `index` of the run seeded `seed`.
///
/// # Errors
/// [`QError::InvalidInput`] for zero shots or an amplitude that is not
/// finite; [`QError::Unsupported`] above [`crate::measure::MAX_SHOTS`];
/// [`QError::Cancelled`].
pub fn sample(
    ctx: &Ctx,
    amplitude: Complex,
    shots: usize,
    seed: u64,
    index: u64,
) -> Result<Sample> {
    let (re, re_error) = quadrature(
        ctx,
        amplitude.re,
        shots,
        derive_seed(seed, STREAM_REAL, index),
    )?;
    let (im, im_error) = quadrature(
        ctx,
        amplitude.im,
        shots,
        derive_seed(seed, STREAM_IMAGINARY, index),
    )?;
    Ok(Sample {
        value: Complex::new(re, im),
        standard_error: [re_error, im_error],
    })
}

/// An engine with a seed, a measurement counter and a running [`Cost`]: what
/// an algorithm that makes many tests holds.
#[derive(Debug, Clone)]
pub struct Meter<'e, 'a> {
    engine: &'e Engine<'a>,
    seed: u64,
    next: u64,
    cost: Cost,
}

impl<'e, 'a> Meter<'e, 'a> {
    /// A meter on `engine`; `None` takes the context's seed.
    #[must_use]
    pub fn new(ctx: &Ctx, engine: &'e Engine<'a>, seed: Option<u64>) -> Self {
        Self {
            engine,
            seed: seed.unwrap_or_else(|| ctx.seed()),
            next: 0,
            cost: Cost::default(),
        }
    }

    /// The engine measured.
    #[must_use]
    pub const fn engine(&self) -> &'e Engine<'a> {
        self.engine
    }

    /// The cost accounted so far.
    #[must_use]
    pub const fn cost(&self) -> Cost {
        self.cost
    }

    /// Read both quadratures of `word`, whose analytic expectation the
    /// caller already holds, and account the two circuits.
    ///
    /// # Errors
    /// As [`sample`].
    pub fn read_at(
        &mut self,
        ctx: &Ctx,
        word: &Word,
        amplitude: Complex,
        readout: Readout,
    ) -> Result<Sample> {
        let index = self.next;
        self.next += 1;
        match readout {
            Readout::Analytic => {
                self.engine.record(&mut self.cost, word, 0);
                Ok(Sample {
                    value: amplitude,
                    standard_error: [0.0, 0.0],
                })
            }
            Readout::Sampled { shots } => {
                let sample = sample(ctx, amplitude, shots, self.seed, index)?;
                self.engine.record(&mut self.cost, word, shots as u64);
                Ok(sample)
            }
        }
    }

    /// Read both quadratures of `word`.
    ///
    /// # Errors
    /// As [`Engine::amplitude`] and [`sample`].
    pub fn read(&mut self, ctx: &Ctx, word: &Word, readout: Readout) -> Result<Sample> {
        let amplitude = self.engine.amplitude(ctx, word)?;
        self.read_at(ctx, word, amplitude, readout)
    }

    /// Read the real quadrature alone of `word`, whose analytic expectation
    /// is `mu`, and account its one circuit: the mean and its standard error.
    ///
    /// # Errors
    /// As [`sample`].
    pub fn read_real_at(
        &mut self,
        ctx: &Ctx,
        word: &Word,
        mu: f64,
        readout: Readout,
    ) -> Result<(f64, f64)> {
        let index = self.next;
        self.next += 1;
        let (depth, time) = self.engine.depth_and_time(word);
        match readout {
            Readout::Analytic => {
                self.cost.record(depth, time, 0);
                Ok((mu, 0.0))
            }
            Readout::Sampled { shots } => {
                let out = sample_real(ctx, mu, shots, self.seed, index)?;
                self.cost.record(depth, time, shots as u64);
                Ok(out)
            }
        }
    }
}

/// Estimate `⟨ψ|V|ψ⟩` for the word `V` in `unitary` on `system`.
///
/// # Errors
/// As [`Engine::new`] and [`Engine::test`].
pub fn run(
    ctx: &Ctx,
    system: &System,
    unitary: Unitary,
    word: &Word,
    options: &Options,
) -> Result<Output> {
    Engine::new(ctx, system, unitary)?.test(ctx, word, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_is_reproducible_and_bounded() {
        let ctx = Ctx::new();
        let z = Complex::new(0.3, -0.6);
        let a = sample(&ctx, z, 4096, 11, 5).unwrap();
        assert_eq!(a, sample(&ctx, z, 4096, 11, 5).unwrap());
        assert_ne!(a, sample(&ctx, z, 4096, 11, 6).unwrap());
        // σ = √((1 − μ²)/N) ≤ 1/64; six σ.
        assert!((a.value.re - 0.3).abs() < 6.0 / 64.0);
        assert!((a.value.im + 0.6).abs() < 6.0 / 64.0);
        // A deterministic outcome has no spread.
        let one = sample(&ctx, Complex::ONE, 100, 3, 0).unwrap();
        assert!((one.value.re - 1.0).abs() < f64::EPSILON);
        assert!(one.standard_error[0].abs() < f64::EPSILON);
        assert!(sample(&ctx, z, 0, 1, 0).is_err());
        assert!(sample(&ctx, Complex::new(f64::NAN, 0.0), 1, 1, 0).is_err());
    }

    #[test]
    fn a_word_counts_both_runs() {
        let word = Word {
            power: 3,
            pauli: None,
            back: 2,
        };
        assert_eq!(word.depth(), 5);
        assert_eq!(Word::power(7).depth(), 7);
        assert!(
            (Unitary::Trotter {
                time: 0.5,
                order: 2,
                steps: 1
            }
            .time()
                - 0.5)
                .abs()
                < f64::EPSILON
        );
    }
}
