//! A rotated surface-code memory experiment under circuit-level noise.
//!
//! The experiment the surface-code literature quotes a logical error rate
//! per round from: prepare a distance-`d` rotated surface code in a logical
//! basis state, measure every stabilizer for `r` rounds, measure the data
//! qubits, decode, and count how often the decoded logical observable is
//! wrong. [`circuit`] writes it as a [`NoisyCircuit`]; [`run`] samples it on
//! the Pauli-frame simulator of [`crate::frame`], decodes every shot with the
//! union-find decoder of [`crate::union_find`] — unweighted, or weighted by
//! log-likelihood through [`run_with`], which also takes the exact
//! minimum-weight perfect-matching decoder of [`crate::matching`] on the same
//! graph — and reports the logical error per shot and per round.
//!
//! # The code and its schedule
//!
//! Data qubit `(i, j)`, `0 ≤ i, j < d`, sits at column `i` and row `j`. A
//! stabilizer sits at each corner `(a, b)`, `0 ≤ a, b ≤ d`, touching the data
//! qubits `NW = (a−1, b−1)`, `NE = (a, b−1)`, `SW = (a−1, b)`, `SE = (a, b)`
//! that exist; it is `X`-type when `a + b` is even and `Z`-type when odd.
//! Interior corners carry weight-4 stabilizers, the top and bottom edges keep
//! only their `X`-type weight-2 stabilizers and the left and right edges only
//! their `Z`-type ones: `d² − 1` stabilizers in all. `Z_L` is `Z` on row 0 and
//! `X_L` is `X` on column 0.
//!
//! One round: reset every ancilla (`Z` basis for a `Z` check, `X` for an `X`
//! check), four layers of `CX` — data to ancilla for a `Z` check, ancilla to
//! data for an `X` check — and measure every ancilla in its basis. `X` checks
//! visit `NW, NE, SW, SE` and `Z` checks `NW, SW, NE, SE`, so the two-qubit
//! error an ancilla fault can spread to its last two data qubits lies across
//! the logical operator it could otherwise shorten (horizontal for `X`
//! checks, against the vertical `X_L`; vertical for `Z` checks). Each layer
//! touches each qubit at most once. That this schedule measures the
//! stabilizers — every declared detector is deterministic without noise — is
//! checked on every run by [`crate::frame::run`]; that it keeps the
//! circuit-level distance at `d` is checked by the tests through
//! [`crate::union_find::Graph::distance`].
//!
//! # Detectors, observable and noise
//!
//! For a `Z`-basis memory the detectors are the `Z` checks: each first-round
//! outcome (deterministic on `|0…0⟩`), the change of each between rounds, and
//! the final data parity on its support against its last outcome; the
//! observable is the parity of the final row-0 data outcomes. An `X`-basis
//! memory is the same with the roles exchanged. Only the memory basis's checks
//! are detectors, because only they see the errors that flip its observable;
//! decoding the other basis separately would not change this count.
//!
//! # Noise
//!
//! [`Noise`] takes each term separately: a two-qubit depolarizing channel
//! after every `CX`, a flip after every reset and before every measurement
//! (in the basis that corrupts it), and two idle terms. The circuit runs in
//! time steps — per round one reset step (the first round's also resets the
//! data), four `CX` steps and one measurement step, then one final data
//! measurement step — and a qubit not acted on in a step takes a one-qubit
//! depolarizing channel of strength `idle` after it; a qubit neither
//! measured nor reset during a step in which others are takes a further one
//! of strength `resonator_idle`. A qubit that is never touched again (an
//! ancilla during the final data measurement) takes nothing: no record reads
//! it. These are the `Idle(p)` and `ResonatorIdle(p)` rules of Gidney,
//! Newman, Fowler and Broughton, "A Fault-Tolerant Honeycomb Memory",
//! Quantum 5, 605 (2021), arXiv:2108.10457, in their table of noisy rules, where they stack; the
//! named presets are rows of their table of noise models:
//!
//! - [`Noise::uniform`]: every gate, reset and measurement term at `p`, no
//!   idling — this module's original model;
//! - [`Noise::sd6`]: SD6, "standard depolarizing" — `CX(p)`, `Init_Z(p)`,
//!   `M_Z(p)`, `Idle(p)`;
//! - [`Noise::si1000`]: SI1000, "superconducting inspired" — two-qubit gates
//!   at `p`, `Init_Z(2p)`, `M_Z(5p)`, `Idle(p/10)`, `ResonatorIdle(2p)`.
//!
//! Two differences from those models as published are this circuit's, not
//! the noise's: bases are changed by `X`-basis resets and measurements
//! rather than Hadamard layers, so the single-qubit-gate term
//! (`AnyClifford₁`) has no gate to act on and a round is six time steps,
//! not the eight the paper counts for the surface code under SD6; and
//! SI1000's two-qubit gate is `CZ`, here `CX` with the same depolarizing
//! channel. Fewer steps mean fewer idle faults, so these rates sit somewhat
//! below published SD6 and SI1000 curves for the same `p`.
//!
//! # Per round
//!
//! From the logical failure probability `P` over `r` rounds, the per-round
//! rate is `p_round = (1 − (1 − 2P)^(1/r))/2`: the rate of independent
//! per-round flips whose odd count gives `P`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::Gate;
use rayon::prelude::*;

use crate::frame::{self, NoisyCircuit};
use crate::union_find::{Decoder, Graph};

/// Largest distance a memory experiment is built for.
pub const MAX_DISTANCE: u32 = 25;

/// Which logical basis the memory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Basis {
    /// `|0_L⟩`, read through `Z_L`; detects `X` errors.
    Z,
    /// `|+_L⟩`, read through `X_L`; detects `Z` errors.
    X,
}

/// Circuit-level noise, each term on its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    /// Two-qubit depolarizing strength after every `CX`.
    pub after_cx: f64,
    /// Flip probability after every reset.
    pub after_reset: f64,
    /// Flip probability before every measurement.
    pub before_measure: f64,
    /// One-qubit depolarizing strength on every qubit not acted on in a time
    /// step (`Idle(p)`).
    pub idle: f64,
    /// One-qubit depolarizing strength on every qubit neither measured nor
    /// reset during a time step in which others are (`ResonatorIdle(p)`),
    /// on top of `idle`.
    pub resonator_idle: f64,
}

impl Noise {
    /// Every gate, reset and measurement term at `p`, no idling: uniform
    /// depolarizing circuit noise.
    #[must_use]
    pub const fn uniform(p: f64) -> Self {
        Self {
            after_cx: p,
            after_reset: p,
            before_measure: p,
            idle: 0.0,
            resonator_idle: 0.0,
        }
    }

    /// SD6 (Gidney *et al.* 2021, table of noise models): gates, resets, measurements and
    /// idling all at `p`.
    #[must_use]
    pub const fn sd6(p: f64) -> Self {
        Self {
            after_cx: p,
            after_reset: p,
            before_measure: p,
            idle: p,
            resonator_idle: 0.0,
        }
    }

    /// SI1000 (Gidney *et al.* 2021, table of noise models): two-qubit gates at `p`,
    /// resets at `2p`, measurements at `5p`, idling at `p/10` and idling
    /// beside a measurement or reset at a further `2p`.
    #[must_use]
    pub fn si1000(p: f64) -> Self {
        Self {
            after_cx: p,
            after_reset: 2.0 * p,
            before_measure: 5.0 * p,
            idle: p / 10.0,
            resonator_idle: 2.0 * p,
        }
    }

    /// The terms in words, for a model line.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "depolarize2({}) after every CX, flip({}) after every reset, flip({}) before every \
             measurement, depolarize1({}) on every idle qubit per time step and \
             depolarize1({}) on every qubit idle beside a measurement or reset step",
            self.after_cx, self.after_reset, self.before_measure, self.idle, self.resonator_idle
        )
    }
}

/// Which decoder a memory experiment runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Decoding {
    /// Union-find with Delfosse and Nickerson's half-edge growth.
    #[default]
    Unweighted,
    /// Union-find with log-likelihood weights in tenths (Huang, Newman and
    /// Brown 2020).
    Weighted,
    /// Exact minimum-weight perfect matching on log-likelihood weights
    /// ([`crate::matching`]).
    Matching,
}

/// One block's decoder.
enum ShotDecoder<'g> {
    UnionFind(Decoder<'g>),
    Matching(crate::matching::Decoder<'g>),
}

impl<'g> ShotDecoder<'g> {
    fn new(graph: &'g Graph, decoding: Decoding) -> Self {
        use crate::union_find::Growth;
        match decoding {
            Decoding::Unweighted => {
                Self::UnionFind(Decoder::with_growth(graph, Growth::Unweighted))
            }
            Decoding::Weighted => Self::UnionFind(Decoder::with_growth(graph, Growth::Weighted)),
            Decoding::Matching => Self::Matching(crate::matching::Decoder::new(graph)),
        }
    }

    fn decode(&mut self, defects: &[usize]) -> Result<u64> {
        match self {
            Self::UnionFind(decoder) => decoder.decode(defects),
            Self::Matching(decoder) => decoder.decode(defects),
        }
    }
}

/// The decoder in words, for a model line.
fn decoder_name(decoding: Decoding) -> &'static str {
    match decoding {
        Decoding::Unweighted => "unweighted union-find decoding (Delfosse and Nickerson 2021)",
        Decoding::Weighted => {
            "weighted union-find decoding, log-likelihood weights in tenths (Huang, Newman and \
             Brown 2020)"
        }
        Decoding::Matching => {
            "minimum-weight perfect matching decoding, log-likelihood weights in millionths, \
             exact blossom matching of each shot's fired detectors (Edmonds 1965)"
        }
    }
}

/// One deterministic Pauli on a data qubit, for checking correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Injection {
    /// The round after whose measurements it acts, `0..rounds`.
    pub round: u32,
    /// The data qubit `(column, row)`.
    pub qubit: (u32, u32),
    /// `X`, `Y` or `Z`.
    pub pauli: qemicore_ops::Pauli,
}

/// A memory experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Memory {
    /// Code distance, odd, `3..=MAX_DISTANCE`.
    pub distance: u32,
    /// Rounds of stabilizer measurement, at least one.
    pub rounds: u32,
    /// Logical basis held.
    pub basis: Basis,
    /// Circuit-level noise.
    pub noise: Noise,
    /// An optional deterministic error.
    pub injection: Option<Injection>,
}

/// Layout of the code on the register: data first, then ancillas.
struct Layout {
    d: usize,
    /// `(ancilla qubit, is X-type, data qubits in schedule order or None)`.
    checks: Vec<(usize, bool, [Option<usize>; 4])>,
}

impl Layout {
    fn new(d: usize) -> Self {
        let data = |i: isize, j: isize| -> Option<usize> {
            let n = isize::try_from(d).ok()?;
            ((0..n).contains(&i) && (0..n).contains(&j))
                .then(|| usize::try_from(j * n + i).ok())
                .flatten()
        };
        let mut checks = Vec::new();
        let mut next = d * d;
        for b in 0..=d {
            for a in 0..=d {
                let x_type = (a + b) % 2 == 0;
                let interior = (1..d).contains(&a) && (1..d).contains(&b);
                let top_bottom = (b == 0 || b == d) && (1..d).contains(&a);
                let left_right = (a == 0 || a == d) && (1..d).contains(&b);
                if !(interior || (top_bottom && x_type) || (left_right && !x_type)) {
                    continue;
                }
                let (ai, bi) = (
                    isize::try_from(a).unwrap_or(0),
                    isize::try_from(b).unwrap_or(0),
                );
                let nw = data(ai - 1, bi - 1);
                let ne = data(ai, bi - 1);
                let sw = data(ai - 1, bi);
                let se = data(ai, bi);
                let order = if x_type {
                    [nw, ne, sw, se]
                } else {
                    [nw, sw, ne, se]
                };
                checks.push((next, x_type, order));
                next += 1;
            }
        }
        Self { d, checks }
    }

    const fn qubits(&self) -> usize {
        self.d * self.d + self.checks.len()
    }
}

fn check(memory: &Memory) -> Result<()> {
    let d = memory.distance;
    if !(3..=MAX_DISTANCE).contains(&d) || d.is_multiple_of(2) {
        return Err(QError::InvalidInput {
            field: "memory.distance".into(),
            message: format!("{d} is not an odd distance in 3..={MAX_DISTANCE}"),
        });
    }
    if memory.rounds == 0 {
        return Err(QError::InvalidInput {
            field: "memory.rounds".into(),
            message: "at least one round is required".into(),
        });
    }
    if let Some(injection) = memory.injection
        && (injection.round >= memory.rounds
            || injection.qubit.0 >= d
            || injection.qubit.1 >= d
            || injection.pauli == qemicore_ops::Pauli::I)
    {
        return Err(QError::InvalidInput {
            field: "memory.injection".into(),
            message: "the injection needs a round, a data qubit and a non-identity Pauli".into(),
        });
    }
    Ok(())
}

/// Idle terms after a time step: `idle` on every qubit the step left alone,
/// and `resonator_idle` too when the step measured or reset others. A zero
/// strength appends nothing, so the uniform model's circuit is the one this
/// module always built.
fn idle(c: &mut NoisyCircuit, noise: &Noise, busy: &[bool], beside_readout: bool) -> Result<()> {
    for (q, &used) in busy.iter().enumerate() {
        if used {
            continue;
        }
        c.depolarize1(q, noise.idle)?;
        if beside_readout {
            c.depolarize1(q, noise.resonator_idle)?;
        }
    }
    Ok(())
}

/// The noisy circuit of `memory`.
///
/// # Errors
/// [`QError::InvalidInput`] for an even or out-of-range distance, zero rounds,
/// an injection outside the code or the experiment, or a noise strength that
/// is not a probability.
pub fn circuit(memory: &Memory) -> Result<NoisyCircuit> {
    check(memory)?;
    let layout = Layout::new(memory.distance as usize);
    let d = layout.d;
    let noise = memory.noise;
    let z_memory = memory.basis == Basis::Z;
    let mut c = NoisyCircuit::new(layout.qubits())?;
    let reset = |c: &mut NoisyCircuit, q: usize, x_basis: bool| -> Result<()> {
        if x_basis {
            c.reset_x(q)?;
            c.z_error(q, noise.after_reset)
        } else {
            c.reset_z(q)?;
            c.x_error(q, noise.after_reset)
        }
    };
    let measure = |c: &mut NoisyCircuit, q: usize, x_basis: bool| -> Result<usize> {
        if x_basis {
            c.z_error(q, noise.before_measure)?;
            c.measure_x(q)
        } else {
            c.x_error(q, noise.before_measure)?;
            c.measure_z(q)
        }
    };
    for q in 0..d * d {
        reset(&mut c, q, !z_memory)?;
    }
    // The checks whose outcomes are detectors: those of the memory's basis.
    let watched: Vec<usize> = (0..layout.checks.len())
        .filter(|&k| layout.checks[k].1 != z_memory)
        .collect();
    let rest = |c: &mut NoisyCircuit, busy: &[bool], beside_readout: bool| {
        idle(c, &noise, busy, beside_readout)
    };
    let qubits = layout.qubits();
    let ancillas_only: Vec<bool> = (0..qubits).map(|q| q >= d * d).collect();
    let mut previous: Vec<Option<usize>> = vec![None; layout.checks.len()];
    for round in 0..memory.rounds {
        for &(ancilla, x_type, _) in &layout.checks {
            reset(&mut c, ancilla, x_type)?;
        }
        // The first round's reset step also resets the data.
        if round > 0 {
            rest(&mut c, &ancillas_only, true)?;
        }
        for layer in 0..4 {
            let mut busy = vec![false; qubits];
            for &(ancilla, x_type, order) in &layout.checks {
                let Some(q) = order[layer] else { continue };
                let (control, target) = if x_type { (ancilla, q) } else { (q, ancilla) };
                c.gate(Gate::Cx, &[control, target])?;
                c.depolarize2(control, target, noise.after_cx)?;
                busy[control] = true;
                busy[target] = true;
            }
            rest(&mut c, &busy, false)?;
        }
        let mut current = vec![None; layout.checks.len()];
        for (k, &(ancilla, x_type, _)) in layout.checks.iter().enumerate() {
            current[k] = Some(measure(&mut c, ancilla, x_type)?);
        }
        rest(&mut c, &ancillas_only, true)?;
        for &k in &watched {
            let now = current[k].unwrap_or_default();
            match previous[k] {
                None => c.detector(&[now])?,
                Some(before) => c.detector(&[before, now])?,
            };
        }
        previous = current;
        if let Some(injection) = memory.injection
            && injection.round == round
        {
            let q = injection.qubit.1 as usize * d + injection.qubit.0 as usize;
            // A certain flip: the frame carries the error, not a gate.
            match injection.pauli {
                qemicore_ops::Pauli::X => c.x_error(q, 1.0)?,
                qemicore_ops::Pauli::Z => c.z_error(q, 1.0)?,
                _ => {
                    c.x_error(q, 1.0)?;
                    c.z_error(q, 1.0)?;
                }
            }
        }
    }
    let mut finals = vec![0; d * d];
    for (q, slot) in finals.iter_mut().enumerate() {
        *slot = measure(&mut c, q, !z_memory)?;
    }
    for &k in &watched {
        let (_, _, order) = layout.checks[k];
        let mut records: Vec<usize> = order.iter().flatten().map(|&q| finals[q]).collect();
        records.push(previous[k].unwrap_or_default());
        c.detector(&records)?;
    }
    // Z_L on row 0, X_L on column 0.
    let logical: Vec<usize> = if z_memory {
        (0..d).map(|i| finals[i]).collect()
    } else {
        (0..d).map(|j| finals[j * d]).collect()
    };
    c.observable(&logical)?;
    Ok(c)
}

/// The outcome of a memory experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The experiment.
    pub memory: Memory,
    /// Shots sampled.
    pub shots: usize,
    /// Shots whose decoded observable was wrong.
    pub failures: usize,
    /// `failures / shots`.
    pub logical_error: f64,
    /// `(1 − (1 − 2P)^(1/r))/2`, or `0.5` once `P ≥ 0.5`.
    pub per_round: f64,
    /// Detectors in the circuit.
    pub detectors: usize,
    /// Edges of the decoding graph.
    pub edges: usize,
    /// The graph-like circuit distance, in faults.
    pub graph_distance: Option<usize>,
    /// Probability of a fault no detector sees but the observable does.
    pub undetectable: f64,
    /// The decoder's growth.
    pub decoding: Decoding,
    /// The method, noise, decoder and per-round convention.
    pub model: String,
}

/// The per-round rate of independent flips whose odd count over `rounds`
/// rounds has probability `p`.
#[must_use]
pub fn per_round(p: f64, rounds: u32) -> f64 {
    if p >= 0.5 {
        return 0.5;
    }
    0.5 * (1.0 - (1.0 - 2.0 * p).powf(1.0 / f64::from(rounds)))
}

/// Sample `shots` shots of `memory` from `seed`, decode each with the
/// unweighted union-find decoder, and count logical failures.
///
/// # Errors
/// As [`run_with`].
pub fn run(ctx: &Ctx, memory: &Memory, shots: usize, seed: u64) -> Result<Outcome> {
    run_with(ctx, memory, Decoding::Unweighted, shots, seed)
}

/// Sample `shots` shots of `memory` from `seed`, decode each with the
/// decoder `decoding` names, and count logical failures.
///
/// The samples depend on the memory and the seed alone, so two decodings
/// run with one seed decode the same shots: their difference is the
/// decoders', not the sampling's.
///
/// # Errors
/// As [`circuit`], [`frame::run`] and [`Graph::from_error_model`];
/// [`QError::Cancelled`].
pub fn run_with(
    ctx: &Ctx,
    memory: &Memory,
    decoding: Decoding,
    shots: usize,
    seed: u64,
) -> Result<Outcome> {
    let c = circuit(memory)?;
    let model = frame::error_model(ctx, &c)?;
    let graph = Graph::from_error_model(&model)?;
    let samples = frame::run(ctx, &c, shots, seed)?;
    // Decode in fixed blocks of shots, each with its own decoder; the count
    // is a sum of integers, so it does not depend on the thread count.
    let blocks: Vec<Result<usize>> = (0..shots.div_ceil(frame::BATCH))
        .into_par_iter()
        .map(|block| {
            ctx.check_cancelled()?;
            let mut decoder = ShotDecoder::new(&graph, decoding);
            let mut failures = 0;
            for shot in block * frame::BATCH..((block + 1) * frame::BATCH).min(shots) {
                let predicted = decoder.decode(&samples.detection_events(shot))?;
                if predicted != samples.observable_flips(shot) {
                    failures += 1;
                }
            }
            Ok(failures)
        })
        .collect();
    let mut failures = 0;
    for block in blocks {
        failures += block?;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "shot counts enter a rate, not a count"
    )]
    let logical_error = if shots == 0 {
        0.0
    } else {
        failures as f64 / shots as f64
    };
    Ok(Outcome {
        memory: *memory,
        shots,
        failures,
        logical_error,
        per_round: per_round(logical_error, memory.rounds),
        detectors: c.detectors().len(),
        edges: graph.edges().len(),
        graph_distance: graph.distance(),
        undetectable: graph.undetectable,
        decoding,
        model: format!(
            "rotated surface-code memory, d={}, {} rounds, {:?} basis; circuit-level noise: \
             {}; Pauli-frame sampling, {} shots, seed {}; {} of the memory basis's detectors; \
             per round = (1 - (1 - 2P)^(1/r))/2.",
            memory.distance,
            memory.rounds,
            memory.basis,
            memory.noise.describe(),
            shots,
            seed,
            decoder_name(decoding)
        ),
    })
}
