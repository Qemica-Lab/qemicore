//! One statevector simulation spread over worker processes.
//!
//! The register of `n` qubits is cut by its top `w` qubits into `W = 2^w`
//! shards of `2^(n−w)` amplitudes; worker `r` (in connection order) holds the
//! amplitudes whose top `w` index bits read `r`. No process ever holds the
//! whole register: that is the point — a register past one node's memory,
//! held by several.
//!
//! # A step on a qubit
//!
//! Every gate is lowered by `qemicore_sim` itself into kernel applications
//! (`shard::lower`, the lowering `Statevector::apply_gate` runs), and each is
//! routed by where its target lies:
//!
//! - **a local target** (below `n − w`): every worker applies it to its own
//!   shard, after checking its rank against the step's sharded controls. No
//!   amplitude moves; consecutive such steps travel as one batch.
//! - **a sharded target with a diagonal or one-sided-phase kernel** (`Z`, `S`,
//!   `T`, `Rz`, `Phase`, `CZ`, `CCZ` and the collapse of a measurement): each
//!   worker multiplies its own amplitudes by its own half of the diagonal.
//!   No amplitude moves either.
//! - **a sharded target with a mixing kernel** (a 2×2 matrix or an exchange:
//!   `H`, `X`, `Rx`, `CX` onto a sharded qubit, …): **pairwise exchange**
//!   between partner shards `r` and `r ⊕ 2^k`. Each side computes
//!   `u₀₀·p + u₀₁·q` or `u₁₀·p + u₁₁·q` from its own amplitudes and the
//!   partner's — the in-process pair update's own expressions
//!   (`shard::apply_half`). How the partner's amplitudes arrive is the
//!   [`Exchange`] mode:
//!   - [`Exchange::Relay`] (the default): through the coordinator, one pair
//!     at a time — the lower partner's selected amplitudes to the upper one,
//!     which applies its side and returns its *previous* amplitudes for the
//!     lower one.
//!   - [`Exchange::Peer`]: over TCP links between the workers themselves
//!     (`peer`), every pair at once; the coordinator sends each side the
//!     kernel and its partner's rank and nothing else.
//!
//! # Remapping
//!
//! With [`ShardOptions::remap`] set, a mixing step on a sharded qubit that
//! the next few instructions mix again is not exchanged: the sharded qubit is
//! first **swapped with a local one** — every pair of partner shards trades
//! half a shard, a pure move of amplitudes — after which the steps on it are
//! local and move nothing. The simulator tracks which logical qubit sits at
//! which bit position (`remap::Map`) and translates every later step. Before
//! anything is summed (a measurement, a reset, a checkpoint, the end of the
//! circuit) the swaps are undone in reverse order, so every reduction runs
//! on the in-process layout. The policy is in `remap`: remap when another
//! mixing step on the same qubit follows within the window, before the next
//! measurement; swap with the local qubit the window touches least.
//!
//! # What the result is
//!
//! **Bitwise the in-process `qemicore_sim::statevector::run`**, for every
//! worker count and every mode — relay, peer, remapped — amplitudes,
//! classical bits and every reduction — by two arguments:
//!
//! 1. *Per amplitude*, every step is the in-process arithmetic: the same
//!    kernel, applied to the same pair, by the same expression; a local step
//!    selects exactly the pairs the in-process sweep selects (global controls
//!    by rank, local ones by index). Exchanges and swaps move bits, never
//!    decimals (`crate::wire`), and a remapped step is the same step on the
//!    same pair of amplitudes, stored at other indices.
//! 2. *Reductions* — a measurement's outcome weights, the squared norm, a
//!    Pauli expectation — are summed on the in-process **grains** (`2^12`
//!    consecutive amplitudes, `shard::REDUCTION_GRAIN`), each from zero by the
//!    simulator's own grain function, and the grain partials are folded
//!    serially in grain order, as `Statevector` folds them. When a shard is a
//!    whole number of grains its worker computes its grains' partials; when
//!    shards are smaller than a grain (under 64 KiB each), the coordinator
//!    assembles each grain from its shards and computes the partial itself.
//!    Either way the partials, and the order they are folded in, are the
//!    in-process ones, on the in-process layout (remapping is undone first).
//!    A measurement therefore draws the same outcome and rescales by the same
//!    factor.
//!
//! So there is no "distributed order" to define and compare to 1e-14: the
//! distributed reduction order *is* the in-process one, and the tests assert
//! bit equality with the in-process run at 1, 2 and 4 shards in every mode.
//!
//! # Losing a worker, and checkpoints
//!
//! A worker that closes, fails a request, or is silent past
//! `Timeouts::silence` is dropped from the session (a worker whose link to a
//! partner breaks reports the *partner* lost). The circuit is then
//! re-sharded over the largest power of two of the workers left (on the
//! coordinator alone when none is left) and resumed:
//!
//! - **from the last checkpoint**, with [`ShardOptions::checkpoint_every`]
//!   set. Every that many instructions, each worker copies its shard and
//!   trades a copy with its *buddy* `r ⊕ 1` — over their link in peer mode,
//!   through the coordinator in relay mode — so every shard's snapshot is
//!   held twice, on two workers; the previous checkpoint is released only
//!   once the new one is complete (`checkpoint`). Checkpoints live **on the workers**; the
//!   coordinator keeps only the position in the circuit, the measurement
//!   stream's state and the classical bits. After a loss the coordinator
//!   rebuilds each new shard from the snapshots (the lost rank's from its
//!   buddy), one shard in flight at a time, checkpoints again in the new
//!   layout, and runs the rest of the circuit.
//! - **from `|0…0⟩`** without checkpoints, or when a shard and its buddy are
//!   both lost, or when the register fits a single shard (there is no buddy).
//!
//! The measurement stream resumes where it stood, and since the result does
//! not depend on the shard count, either way ends in the same bits —
//! including when the loss is noticed during a later query, which resumes the
//! circuit and then answers.
//!
//! # Memory and communication
//!
//! At rest each worker holds `16·2^(n−w)` bytes, and with checkpoints twice
//! that again (its snapshot and its buddy's) — twice more while a new
//! checkpoint is written beside the last one; during an exchange a few
//! shard-sized buffers more. The coordinator holds one shard in flight during
//! a relayed exchange or a restore, one grain during an assembled reduction,
//! and nothing at rest. The register's size per node falls by `W`: 34 qubits
//! (256 GiB) over 16 workers is 16 GiB each, the in-process ceiling.
//!
//! Per mixing step on a sharded qubit with `c` local controls, every selected
//! pair moves `2·2^(n−w−c)` amplitudes in each direction: relayed,
//! uncontrolled, the whole register — `16·2^n` bytes — passes through the
//! coordinator once in and once out; over links, the same amount moves
//! between the workers and the coordinator sends one small request per
//! shard. A remapping swap moves half of every shard (`8·2^n` bytes in all),
//! once to remap and once to undo. Diagonal steps and local steps move no
//! amplitude. A Pauli expectation whose X part reaches a sharded qubit moves
//! one shard per worker, through the coordinator or over the links. A
//! checkpoint moves the whole register once between buddies (through the
//! coordinator, twice, in relay mode). [`Traffic`] counts what a run moved,
//! including the coordinator's bytes on the wire.
//!
//! # What is not here
//!
//! - **Remapping across a reduction**: a measurement undoes every swap first;
//!   reductions on a permuted layout would sum in another order.
//! - **Checkpoints of a single shard**, and **on the coordinator**: a
//!   one-shard run has no buddy and resumes from `|0…0⟩`; nothing is kept
//!   where the coordinator's memory would bound the register.
//! - **Sampling** basis states from the final state (`Statevector::sample`)
//!   and inner products between two sharded states.
//! - A shard larger than the in-process ceiling (`MAX_QUBITS` qubits); the
//!   register is bounded by the workers' count and memory only.
//! - MPI (by decision), GPU memory, recovery from losing the coordinator,
//!   and links that survive a lost worker (a resumed run links afresh).

mod checkpoint;
mod holder;
mod peer;
mod remap;

pub(crate) use holder::{Station, is_work};

use std::sync::atomic::{AtomicU64, Ordering};

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Instruction};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::shard::{self, REDUCTION_GRAIN, Step};
use qemicore_sim::statevector::{MAX_QUBITS, Options};

use crate::coordinator::{Ledger, Session, await_reply, cancelled_error, unexpected};
use crate::token::SessionToken;
use crate::wire::{Frame, Message, ShardReduction, Watch, WireError, frame_len, write_frame};
use checkpoint::Checkpoint;
use holder::{Holder, Layout, Op, complex};
use remap::Map;

/// Local steps sent in one request at most.
pub const MAX_BATCH: usize = 256;

/// How the amplitudes of a mixing step on a sharded qubit travel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Exchange {
    /// Through the coordinator, one pair of shards at a time.
    #[default]
    Relay,
    /// Over TCP links between the workers, every pair at once; the
    /// coordinator only orchestrates.
    Peer,
}

/// How a sharded run is carried out. None of it changes a bit of the
/// result; all of it changes what moves where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardOptions {
    /// How exchanges travel.
    pub exchange: Exchange,
    /// Remap a sharded qubit to a local position when another mixing step on
    /// it follows within this many instructions (before the next measurement
    /// or reset); `None` never remaps.
    pub remap: Option<usize>,
    /// Checkpoint the shards every this many instructions; `None` never
    /// checkpoints, and a lost worker restarts the circuit from `|0…0⟩`.
    pub checkpoint_every: Option<usize>,
}

impl Default for ShardOptions {
    fn default() -> Self {
        Self::RELAY
    }
}

impl ShardOptions {
    /// Exchanges relayed by the coordinator, no remapping, no checkpoints:
    /// the default.
    pub const RELAY: Self = Self {
        exchange: Exchange::Relay,
        remap: None,
        checkpoint_every: None,
    };

    fn check(self) -> Result<()> {
        for (field, value) in [
            ("dist.statevector.remap", self.remap),
            ("dist.statevector.checkpoint_every", self.checkpoint_every),
        ] {
            if value == Some(0) {
                return Err(QError::InvalidInput {
                    field: field.into(),
                    message: "a window or interval of zero instructions; leave it unset instead"
                        .into(),
                });
            }
        }
        Ok(())
    }
}

/// What a run moved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Requests carrying runs of local and diagonal steps.
    pub batches: u64,
    /// Mixing steps on a sharded qubit, each an exchange between every
    /// selected pair of shards.
    pub exchanges: u64,
    /// Reductions: measurements, norms, Pauli terms.
    pub reductions: u64,
    /// Amplitudes the coordinator received from workers.
    pub amplitudes_in: u64,
    /// Amplitudes the coordinator sent to workers.
    pub amplitudes_out: u64,
    /// Amplitudes the workers sent each other over their links.
    pub amplitudes_peer: u64,
    /// Swaps that brought a sharded qubit to a local position.
    pub remaps: u64,
    /// Swaps undone before a reduction, a checkpoint or the end.
    pub unmaps: u64,
    /// Checkpoints taken.
    pub checkpoints: u64,
    /// Bytes of every frame the coordinator sent its workers (heartbeats
    /// aside).
    pub bytes_out: u64,
    /// Bytes of every reply the coordinator read from its workers
    /// (heartbeats aside).
    pub bytes_in: u64,
}

impl Traffic {
    /// The coordinator's bytes on the wire, both ways.
    #[must_use]
    pub const fn coordinator_bytes(&self) -> u64 {
        self.bytes_in + self.bytes_out
    }
}

/// What a run returns; the state itself stays on the workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// The classical register; a bit never written reads `false`.
    pub clbits: Vec<bool>,
    /// Number of `Measure` instructions executed.
    pub measurements: usize,
    /// Number of `Reset` instructions executed.
    pub resets: usize,
    /// Qubits of the register.
    pub qubits: usize,
    /// Shards the final, successful pass used.
    pub shards: usize,
    /// Whether those shards were on workers (`false`: on the coordinator).
    pub on_workers: bool,
    /// Passes restarted because a worker was lost.
    pub restarts: u32,
    /// Of those, the passes that resumed from a checkpoint rather than from
    /// `|0…0⟩`.
    pub resumed: u32,
    /// What the passes that built the final state moved: from the last start
    /// at `|0…0⟩`, through every resume.
    pub traffic: Traffic,
}

/// A statevector simulator whose register is sharded over the workers of a
/// [`Session`].
pub struct DistributedStatevector {
    session: Session,
    options: ShardOptions,
    resident: Option<Resident>,
    checkpoint: Option<Checkpoint>,
}

impl std::fmt::Debug for DistributedStatevector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedStatevector")
            .field("session", &self.session)
            .field("options", &self.options)
            .field("output", &self.resident.as_ref().map(|r| &r.output))
            .finish_non_exhaustive()
    }
}

/// The state of the last run, held by its hosts.
struct Resident {
    circuit: Circuit,
    options: Options,
    run: u64,
    layout: Layout,
    hosts: Vec<Host>,
    /// Whether the hosts are linked with each other.
    linked: bool,
    output: Output,
}

/// Where one shard lives.
enum Host {
    /// On the coordinator: no worker is left.
    Local(Station),
    /// On the worker at this index of the session's links.
    Remote(usize),
}

/// Why a pass stopped.
enum Stop {
    /// Workers lost, by link index, with the reason.
    Lost(Vec<(usize, String)>),
    /// Cancelled while these links had a request in flight.
    Cancelled(Vec<usize>),
    /// An error that is not a lost worker.
    Failed(QError),
}

impl From<QError> for Stop {
    fn from(e: QError) -> Self {
        Self::Failed(e)
    }
}

type Pass<T> = std::result::Result<T, Stop>;

static RUNS: AtomicU64 = AtomicU64::new(1);

/// Where a pass stands in its circuit: what a checkpoint keeps besides the
/// amplitudes.
#[derive(Debug, Clone)]
struct Progress {
    /// The next instruction.
    next: usize,
    /// The measurement stream.
    rng: SplitMix64,
    clbits: Vec<bool>,
    measurements: usize,
    resets: usize,
}

impl Progress {
    fn start(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Self {
        Self {
            next: 0,
            rng: SplitMix64::new(options.seed.unwrap_or_else(|| ctx.seed())),
            clbits: vec![false; circuit.clbits()],
            measurements: 0,
            resets: 0,
        }
    }
}

impl DistributedStatevector {
    /// A simulator over the workers of `session`, relaying exchanges through
    /// the coordinator, without remapping or checkpoints.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the session's worker count is neither
    /// zero (the coordinator simulates alone) nor a power of two.
    pub fn new(session: Session) -> Result<Self> {
        Self::with_options(session, ShardOptions::default())
    }

    /// A simulator over the workers of `session`, run as `options` say.
    ///
    /// # Errors
    /// As [`Self::new`], and [`QError::InvalidInput`] for a remapping window
    /// or checkpoint interval of zero.
    pub fn with_options(session: Session, options: ShardOptions) -> Result<Self> {
        options.check()?;
        let live = session.live();
        if live != 0 && !live.is_power_of_two() {
            return Err(QError::InvalidInput {
                field: "dist.workers".into(),
                message: format!(
                    "a statevector is sharded over a power of two of workers; {live} were \
                     given — start {} or {}",
                    prev_power_of_two(live),
                    live.next_power_of_two()
                ),
            });
        }
        Ok(Self {
            session,
            options,
            resident: None,
            checkpoint: None,
        })
    }

    /// How runs are carried out.
    #[must_use]
    pub fn options(&self) -> ShardOptions {
        self.options
    }

    /// Change how the next run is carried out.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a remapping window or checkpoint interval
    /// of zero.
    pub fn set_options(&mut self, options: ShardOptions) -> Result<()> {
        options.check()?;
        self.options = options;
        Ok(())
    }

    /// Workers still in the session.
    #[must_use]
    pub fn live_workers(&self) -> usize {
        self.session.live()
    }

    /// The session's record of lost workers (a [`crate::Lost`]'s `build` is
    /// the run it was lost in).
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.session.ledger()
    }

    /// The output of the last run, if its state is still held.
    #[must_use]
    pub fn output(&self) -> Option<&Output> {
        self.resident.as_ref().map(|r| &r.output)
    }

    /// Execute `circuit` from `|0…0⟩`, the state staying on the workers for
    /// the queries below. `options.seed` seeds the measurement stream (else
    /// `Ctx::seed`); `options.parallel_threshold_qubits` is not used — each
    /// holder threads by its own shard size, which changes no bit.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when there are more shards than half the
    /// register's amplitudes (`w > n − 1`), for a gate the in-process
    /// simulator refuses, when a worker cannot hold its shard, or when the
    /// workers cannot link with each other in peer mode;
    /// [`QError::Unsupported`] for a shard past the in-process ceiling;
    /// [`QError::MemoryExceeded`] on the coordinator when it holds the
    /// register alone; [`QError::Cancelled`], which drops the workers that
    /// had a request in flight; [`QError::Numeric`] from a measurement, as in
    /// process. Lost workers are not errors: the run resumes without them.
    pub fn run(&mut self, ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<Output> {
        self.release();
        self.execute(ctx, circuit.clone(), options.clone(), 0, 0)
    }

    fn execute(
        &mut self,
        ctx: &Ctx,
        circuit: Circuit,
        options: Options,
        mut restarts: u32,
        mut resumed: u32,
    ) -> Result<Output> {
        loop {
            ctx.check_cancelled()?;
            let run = RUNS.fetch_add(1, Ordering::Relaxed);
            let resume = self
                .checkpoint
                .as_ref()
                .filter(|cp| cp.recoverable(&self.session))
                .cloned();
            if resume.is_some() {
                resumed += 1;
            } else {
                // A fresh start replaces every snapshot on the workers.
                self.checkpoint = None;
            }
            match self.attempt(ctx, &circuit, &options, run, resume.as_ref()) {
                Ok((layout, hosts, linked, mut output)) => {
                    output.restarts = restarts;
                    output.resumed = resumed;
                    self.resident = Some(Resident {
                        circuit,
                        options,
                        run,
                        layout,
                        hosts,
                        linked,
                        output: output.clone(),
                    });
                    return Ok(output);
                }
                Err(stop) => {
                    self.settle(ctx, stop, run)?;
                    restarts += 1;
                }
            }
        }
    }

    /// After a stopped pass: drop what was lost and return `Ok` to restart,
    /// or the error.
    fn settle(&mut self, ctx: &Ctx, stop: Stop, run: u64) -> Result<()> {
        match stop {
            Stop::Lost(lost) => {
                for (index, reason) in lost {
                    self.session.drop_link(index, run, reason);
                }
                Ok(())
            }
            Stop::Cancelled(in_flight) => {
                for index in in_flight {
                    self.session
                        .drop_link(index, run, "cancelled with a request in flight".into());
                }
                Err(cancelled_error(ctx))
            }
            Stop::Failed(e) => Err(e),
        }
    }

    /// One pass of the circuit over the workers live now, from `|0…0⟩` or
    /// from a checkpoint.
    fn attempt(
        &mut self,
        ctx: &Ctx,
        circuit: &Circuit,
        options: &Options,
        run: u64,
        resume: Option<&Checkpoint>,
    ) -> Pass<(Layout, Vec<Host>, bool, Output)> {
        let live: Vec<usize> = self
            .session
            .links
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.as_ref().map(|_| i))
            .collect();
        let shards = prev_power_of_two(live.len()).max(1);
        let layout = Layout {
            qubits: circuit.qubits(),
            global: shards.trailing_zeros() as usize,
        };
        check_layout(layout, live.len())?;
        let mut hosts: Vec<Host> = if live.is_empty() {
            vec![Host::Local(Station::holding(Holder::open(
                ctx, run, layout, 0,
            )?))]
        } else {
            live[..shards].iter().map(|&i| Host::Remote(i)).collect()
        };
        let progress = resume.map_or_else(
            || Progress::start(ctx, circuit, options),
            |cp| cp.progress.clone(),
        );
        let mut exec = Exec {
            ctx,
            session: &mut self.session,
            hosts: &mut hosts,
            layout,
            run,
            batch: Vec::new(),
            traffic: resume.map_or_else(Traffic::default, |cp| cp.traffic),
            plan: self.options,
            map: Map::identity(layout.qubits),
            linked: false,
            checkpoint: Some(&mut self.checkpoint),
        };
        let outcome = exec.pass(circuit, progress, resume);
        let linked = exec.linked;
        match outcome {
            Ok(mut output) => {
                output.traffic = exec.traffic;
                output.shards = shards;
                output.on_workers = !live.is_empty();
                Ok((layout, hosts, linked, output))
            }
            Err(stop) => {
                let skip: Vec<usize> = match &stop {
                    Stop::Lost(l) => l.iter().map(|(i, _)| *i).collect(),
                    Stop::Cancelled(c) => c.clone(),
                    Stop::Failed(_) => Vec::new(),
                };
                close(&mut self.session, &hosts, run, &skip);
                Err(stop)
            }
        }
    }

    /// Free the last run's shards and forget its checkpoint. Best effort.
    fn release(&mut self) {
        self.checkpoint = None;
        if let Some(resident) = self.resident.take() {
            close(&mut self.session, &resident.hosts, resident.run, &[]);
        }
    }

    /// Answer a query from the resident state, resuming the circuit when a
    /// worker is lost on the way.
    fn query<T>(&mut self, ctx: &Ctx, f: impl Fn(&mut Exec<'_>) -> Pass<T>) -> Result<T> {
        loop {
            ctx.check_cancelled()?;
            let Some(resident) = self.resident.as_mut() else {
                return Err(QError::InvalidInput {
                    field: "dist.statevector".into(),
                    message: "no state is held: run a circuit first".into(),
                });
            };
            let mut exec = Exec {
                ctx,
                session: &mut self.session,
                hosts: &mut resident.hosts,
                layout: resident.layout,
                run: resident.run,
                batch: Vec::new(),
                traffic: Traffic::default(),
                plan: self.options,
                map: Map::identity(resident.layout.qubits),
                // The run's links stay up until its shards are closed.
                linked: resident.linked,
                checkpoint: None,
            };
            let stop = match f(&mut exec) {
                Ok(value) => return Ok(value),
                Err(stop) => stop,
            };
            let Some(resident) = self.resident.take() else {
                continue;
            };
            let skip: Vec<usize> = match &stop {
                Stop::Lost(l) => l.iter().map(|(i, _)| *i).collect(),
                Stop::Cancelled(c) => c.clone(),
                Stop::Failed(_) => Vec::new(),
            };
            close(&mut self.session, &resident.hosts, resident.run, &skip);
            self.settle(ctx, stop, resident.run)?;
            let (restarts, resumed) = (resident.output.restarts + 1, resident.output.resumed);
            self.execute(ctx, resident.circuit, resident.options, restarts, resumed)?;
        }
    }

    fn qubits(&self) -> Result<usize> {
        self.resident
            .as_ref()
            .map(|r| r.layout.qubits)
            .ok_or_else(|| QError::InvalidInput {
                field: "dist.statevector".into(),
                message: "no state is held: run a circuit first".into(),
            })
    }

    /// `⟨ψ|ψ⟩`, bitwise `Statevector::norm_squared`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] before any run; cancellation.
    pub fn norm_squared(&mut self, ctx: &Ctx) -> Result<f64> {
        self.query(ctx, |exec| {
            let partials = exec.reduce(ShardReduction::Norm)?;
            Ok(partials.into_iter().fold(0.0, |acc, x| acc + x))
        })
    }

    /// Probability that measuring `qubit` reads `1`, bitwise
    /// `Statevector::probability_one`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register or before
    /// any run; cancellation.
    pub fn probability_one(&mut self, ctx: &Ctx, qubit: usize) -> Result<f64> {
        let n = self.qubits()?;
        if qubit >= n {
            return Err(QError::InvalidInput {
                field: "statevector.qubit".into(),
                message: format!("qubit {qubit} is outside a register of {n}"),
            });
        }
        self.query(ctx, |exec| {
            let [p0, p1] = exec.weights(qubit)?;
            Ok(p1 / (p0 + p1))
        })
    }

    /// `⟨ψ|P|ψ⟩`, bitwise `Statevector::expectation`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a string outside the register or before
    /// any run; cancellation.
    pub fn expectation(&mut self, ctx: &Ctx, string: &PauliString) -> Result<f64> {
        let n = self.qubits()?;
        check_string(string, n)?;
        self.query(ctx, |exec| Ok(exec.bilinear(string)?.re))
    }

    /// `⟨ψ|H|ψ⟩` term by term in the sum's canonical order, bitwise
    /// `Statevector::expectation_sum`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a sum on another register or before any
    /// run; cancellation.
    pub fn expectation_sum(&mut self, ctx: &Ctx, sum: &PauliSum) -> Result<Complex> {
        let n = self.qubits()?;
        if sum.qubits() != n {
            return Err(QError::InvalidInput {
                field: "statevector.pauli_sum".into(),
                message: format!(
                    "the operator is declared on {} qubits and the state on {n}",
                    sum.qubits()
                ),
            });
        }
        for (string, _) in sum.terms() {
            check_string(string, n)?;
        }
        self.query(ctx, |exec| {
            let mut total = Complex::ZERO;
            for (string, coefficient) in sum.terms() {
                exec.ctx.check_cancelled()?;
                total += *coefficient * Complex::real(exec.bilinear(string)?.re);
            }
            Ok(total)
        })
    }

    /// Every amplitude, gathered on the coordinator in index order — for a
    /// register that fits it; the point of sharding is one that does not.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] when `16·2^n` bytes do not fit the budget;
    /// [`QError::InvalidInput`] before any run; cancellation.
    pub fn amplitudes(&mut self, ctx: &Ctx) -> Result<Vec<Complex>> {
        let n = self.qubits()?;
        let bytes = 1u64
            .checked_shl(u32::try_from(n).unwrap_or(u32::MAX))
            .unwrap_or(u64::MAX)
            .saturating_mul(size_of::<Complex>() as u64);
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        self.query(ctx, |exec| {
            let shards = exec.layout.shards();
            exec.gather(0..shards)
        })
    }
}

/// Execute `circuit` from `|0…0⟩` with its register sharded over the
/// workers of `session`, returning the simulator — which holds the final
/// state for [`DistributedStatevector::expectation_sum`] and the other
/// queries — and the run's output.
///
/// # Errors
/// As [`DistributedStatevector::new`] and [`DistributedStatevector::run`].
pub fn run(
    ctx: &Ctx,
    session: Session,
    circuit: &Circuit,
    options: &Options,
) -> Result<(DistributedStatevector, Output)> {
    run_with(ctx, session, circuit, options, ShardOptions::default())
}

/// [`run`], carried out as `shard` says: exchange over links, remapping,
/// checkpoints.
///
/// # Errors
/// As [`DistributedStatevector::with_options`] and
/// [`DistributedStatevector::run`].
pub fn run_with(
    ctx: &Ctx,
    session: Session,
    circuit: &Circuit,
    options: &Options,
    shard: ShardOptions,
) -> Result<(DistributedStatevector, Output)> {
    let mut simulator = DistributedStatevector::with_options(session, shard)?;
    let output = simulator.run(ctx, circuit, options)?;
    Ok((simulator, output))
}

impl Drop for DistributedStatevector {
    fn drop(&mut self) {
        self.release();
    }
}

/// Tell the remote hosts a run is over, skipping links out of step. No reply
/// is awaited; a failure here is noticed by the next request, if any.
fn close(session: &mut Session, hosts: &[Host], run: u64, skip: &[usize]) {
    for host in hosts {
        if let Host::Remote(index) = *host
            && !skip.contains(&index)
            && let Some(link) = session.links[index].as_mut()
        {
            let _ = write_frame(&mut link.stream, &Message::ShardClose { run }, &[]);
        }
    }
}

fn prev_power_of_two(k: usize) -> usize {
    if k == 0 {
        0
    } else {
        1 << (usize::BITS - 1 - k.leading_zeros())
    }
}

/// The refusals of a layout, before any worker is asked.
fn check_layout(layout: Layout, workers: usize) -> Result<()> {
    let n = layout.qubits;
    if layout.global > 0 && layout.global >= n {
        return Err(QError::InvalidInput {
            field: "dist.workers".into(),
            message: format!(
                "{} shards of a {n}-qubit register leave no qubit inside a shard (w = {} > n − \
                 1 = {}); use at most {} workers for this register",
                layout.shards(),
                layout.global,
                n.saturating_sub(1),
                1usize << n.saturating_sub(1)
            ),
        });
    }
    if layout.local() > MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!(
                "a {n}-qubit register over {} shards ({} qubits a shard)",
                layout.shards(),
                layout.local()
            ),
            hint: Some(format!(
                "a shard stops at the in-process ceiling of {MAX_QUBITS} qubits; {} workers \
                 would bring it there, {workers} are live",
                1u128 << (n - MAX_QUBITS).min(127)
            )),
        });
    }
    Ok(())
}

fn check_string(string: &PauliString, n: usize) -> Result<()> {
    if n < 64 && (string.x | string.z) >> n != 0 {
        return Err(QError::InvalidInput {
            field: "statevector.pauli".into(),
            message: format!("the Pauli string acts outside a register of {n} qubits"),
        });
    }
    Ok(())
}

/// The reply a request expects.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Expect {
    Done,
    Data,
    Partials,
    Address,
}

/// A request posted to one host: answered already (the coordinator's own
/// shard) or awaited from a worker.
enum Posted {
    Ready(Frame),
    Waiting(usize),
}

/// One pass (or query) over the hosts of one run.
struct Exec<'a> {
    ctx: &'a Ctx,
    session: &'a mut Session,
    hosts: &'a mut [Host],
    layout: Layout,
    run: u64,
    batch: Vec<Op>,
    traffic: Traffic,
    plan: ShardOptions,
    /// Where each logical qubit sits; the identity unless remapped.
    map: Map,
    /// Whether the run's workers are linked with each other.
    linked: bool,
    /// The simulator's checkpoint, which a pass replaces; `None` in a query,
    /// which takes none.
    checkpoint: Option<&'a mut Option<Checkpoint>>,
}

impl Exec<'_> {
    /// Open or restore the shards, link the workers, and run the circuit
    /// from `progress`.
    fn pass(
        &mut self,
        circuit: &Circuit,
        progress: Progress,
        resume: Option<&Checkpoint>,
    ) -> Pass<Output> {
        match resume {
            Some(cp) => self.restore(cp)?,
            None => self.open()?,
        }
        self.link()?;
        if resume.is_some() {
            // The restored state is the checkpoint's, now in this layout.
            self.checkpoint(&progress)?;
        }
        self.evolve(circuit, progress)
    }

    /// Every host opens its shard of `|0…0⟩`. A worker that cannot is a
    /// configuration error, not a loss: the next would fail the same way.
    fn open(&mut self) -> Pass<()> {
        if matches!(self.hosts, [Host::Local(_)]) {
            // Opened by the pass itself, so that the budget's refusal is the
            // coordinator's own error.
            return Ok(());
        }
        let (run, layout) = (self.run, self.layout);
        let result = self.each(Expect::Done, |rank| {
            (
                Message::ShardOpen {
                    run,
                    qubits: layout.qubits as u64,
                    global: layout.global as u64,
                    rank: rank as u64,
                },
                Vec::new(),
            )
        });
        self.configuration(result, "could not hold its shard")
            .map(|_| ())
    }

    /// A failure a worker reports, rather than a lost connection, as a named
    /// configuration error; losses stay losses.
    fn configuration<T>(&self, result: Pass<T>, what: &str) -> Pass<T> {
        match result {
            Err(Stop::Lost(lost)) => {
                if let Some((index, reason)) =
                    lost.iter().find(|(_, r)| r.contains("worker failed"))
                {
                    let address = self.session.links[*index]
                        .as_ref()
                        .map(|l| l.address.to_string())
                        .unwrap_or_default();
                    return Err(Stop::Failed(QError::InvalidInput {
                        field: format!("dist.workers[{index}]"),
                        message: format!("worker {address} {what}: {reason}"),
                    }));
                }
                Err(Stop::Lost(lost))
            }
            other => other,
        }
    }

    /// In peer mode, have every worker of the run link with every other.
    fn link(&mut self) -> Pass<()> {
        self.linked = false;
        if self.plan.exchange != Exchange::Peer
            || self.layout.shards() < 2
            || matches!(self.hosts, [Host::Local(_)])
        {
            return Ok(());
        }
        let run = self.run;
        let frames = self.each(Expect::Address, |_| {
            (Message::ShardPeerListen { run }, Vec::new())
        });
        let frames = self.configuration(frames, "could not open a link listener")?;
        let addresses: Vec<String> = frames
            .into_iter()
            .filter_map(|f| match f.message {
                Message::ShardPeerAddress { address, .. } => Some(address),
                _ => None,
            })
            .collect();
        let token = SessionToken::generate()?.to_hex();
        let silence_ms =
            u64::try_from(self.session.timeouts.silence.as_millis()).unwrap_or(u64::MAX);
        let result = self.each(Expect::Done, |_| {
            (
                Message::ShardPeerTable {
                    run,
                    token: token.clone(),
                    addresses: addresses.clone(),
                    silence_ms,
                },
                Vec::new(),
            )
        });
        self.configuration(
            result,
            "could not link with the other workers (set the exchange to relay where workers \
             cannot reach each other)",
        )?;
        self.linked = true;
        Ok(())
    }

    /// The circuit from `progress` on, instruction by instruction, as
    /// `statevector::evolve`, checkpointing on the way.
    fn evolve(&mut self, circuit: &Circuit, mut progress: Progress) -> Pass<Output> {
        let n = self.layout.qubits;
        let instructions = circuit.instructions();
        let window = self.plan.remap.unwrap_or(0);
        let start = progress.next;
        for (index, instruction) in instructions.iter().enumerate().skip(start) {
            self.ctx.check_cancelled()?;
            if let Some(every) = self.plan.checkpoint_every
                && index > start
                && index.is_multiple_of(every)
            {
                progress.next = index;
                self.checkpoint(&progress)?;
            }
            let ahead = &instructions[index + 1..(index + 1 + window).min(instructions.len())];
            match instruction {
                Instruction::Gate {
                    gate,
                    qubits,
                    condition,
                } => {
                    if condition.is_none_or(|c| progress.clbits[c]) {
                        for step in shard::lower(*gate, qubits, n)? {
                            self.step(step, ahead)?;
                        }
                    }
                }
                Instruction::Measure { qubit, clbit } => {
                    progress.clbits[*clbit] = self.measure(*qubit, &mut progress.rng)?;
                    progress.measurements += 1;
                }
                Instruction::Reset { qubit } => {
                    if self.measure(*qubit, &mut progress.rng)? {
                        self.step(shard::flip(*qubit), ahead)?;
                    }
                    progress.resets += 1;
                }
            }
        }
        self.unmap()?;
        if let Some(factor) = shard::phase_factor(circuit.global_phase())? {
            self.batch.push(Op::Rotate(factor));
        }
        self.flush()?;
        Ok(Output {
            clbits: progress.clbits,
            measurements: progress.measurements,
            resets: progress.resets,
            qubits: n,
            shards: self.layout.shards(),
            on_workers: false,
            restarts: 0,
            resumed: 0,
            traffic: Traffic::default(),
        })
    }

    /// A measurement, as `Statevector::measure`: one draw, the outcome
    /// weights, the collapse.
    fn measure(&mut self, qubit: usize, rng: &mut SplitMix64) -> Pass<bool> {
        let draw = rng.next_f64();
        let [p0, p1] = self.weights(qubit)?;
        let (outcome, step) = shard::collapse(qubit, p0, p1, draw)?;
        self.step(step, &[])?;
        Ok(outcome)
    }

    /// Route one step, given in logical numbering: into the batch, through a
    /// remapping swap, or an exchange.
    fn step(&mut self, step: Step, ahead: &[Instruction]) -> Pass<()> {
        let physical = self.map.physical(&step);
        if physical.target() < self.layout.local() || !physical.mixes() {
            return self.push(physical);
        }
        if self.plan.remap.is_some() && remap::worth(step.target(), ahead, self.layout.qubits) {
            let slot = remap::choose(&self.map, self.layout.local(), ahead, self.layout.qubits);
            self.remap(physical.target(), slot)?;
            return self.push(self.map.physical(&step));
        }
        self.flush()?;
        self.exchange(physical)
    }

    fn push(&mut self, step: Step) -> Pass<()> {
        self.batch.push(Op::Step(step));
        if self.batch.len() >= MAX_BATCH {
            self.flush()?;
        }
        Ok(())
    }

    /// Send the batched steps to every host.
    fn flush(&mut self) -> Pass<()> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let mut values = Vec::new();
        let ops: Vec<_> = self.batch.iter().map(|op| op.encode(&mut values)).collect();
        self.batch.clear();
        let run = self.run;
        self.each(Expect::Done, |_| {
            (
                Message::ShardSteps {
                    run,
                    ops: ops.clone(),
                },
                values.clone(),
            )
        })?;
        self.traffic.batches += 1;
        Ok(())
    }

    /// A mixing step on a sharded qubit, in physical numbering: every
    /// selected pair of partner shards trades amplitudes, over their link or
    /// through the coordinator.
    fn exchange(&mut self, step: Step) -> Pass<()> {
        let local = self.layout.local();
        let bit = 1usize << (step.target() - local);
        let global_controls = step.controls() >> local;
        let local_controls = step.controls() & self.layout.local_mask();
        let mut kernel = Vec::new();
        let op = Op::Step(step).encode(&mut kernel);
        let run = self.run;
        if self.linked {
            let ranks: Vec<usize> = (0..self.layout.shards())
                .filter(|r| r & global_controls == global_controls)
                .collect();
            self.some(&ranks, Expect::Done, |rank| {
                (
                    Message::ShardPeerPair {
                        run,
                        op,
                        partner: (rank ^ bit) as u64,
                    },
                    kernel.clone(),
                )
            })?;
            let active = self.layout.shard_len() >> local_controls.count_ones();
            self.traffic.amplitudes_peer += (ranks.len() * active) as u64;
            self.traffic.exchanges += 1;
            return Ok(());
        }
        for lower in 0..self.layout.shards() {
            if lower & bit != 0 || lower & global_controls != global_controls {
                continue;
            }
            let upper = lower | bit;
            let theirs = self.fetch(lower, local_controls)?;
            let mut payload = kernel.clone();
            payload.extend_from_slice(&theirs);
            drop(theirs);
            let pair = |upper: bool| Message::ShardPair {
                run,
                op,
                upper,
                give_back: upper,
            };
            let before = self.call(upper, &pair(true), &payload, Expect::Data)?;
            self.traffic.amplitudes_out += (payload.len() - kernel.len()) as u64 / 2;
            drop(payload);
            self.traffic.amplitudes_in += before.payload.len() as u64 / 2;
            let mut payload = kernel.clone();
            payload.extend(before.payload);
            self.call(lower, &pair(false), &payload, Expect::Done)?;
            self.traffic.amplitudes_out += (payload.len() - kernel.len()) as u64 / 2;
        }
        self.traffic.exchanges += 1;
        Ok(())
    }

    /// The selected amplitudes of one shard, as `(re, im)` pairs.
    fn fetch(&mut self, rank: usize, controls: usize) -> Pass<Vec<f64>> {
        let message = Message::ShardFetch {
            run: self.run,
            controls: controls as u64,
        };
        let frame = self.call(rank, &message, &[], Expect::Data)?;
        self.traffic.amplitudes_in += frame.payload.len() as u64 / 2;
        Ok(frame.payload)
    }

    /// Whole shards `ranks`, concatenated in index order.
    fn gather(&mut self, ranks: std::ops::Range<usize>) -> Pass<Vec<Complex>> {
        let mut out = Vec::with_capacity(ranks.len() * self.layout.shard_len());
        for rank in ranks {
            let values = self.fetch(rank, 0)?;
            out.extend(complex(&values).map_err(|m| self.malformed(rank, m))?);
        }
        Ok(out)
    }

    fn weights(&mut self, qubit: usize) -> Pass<[f64; 2]> {
        let partials = self.reduce(ShardReduction::Weights {
            qubit: qubit as u64,
        })?;
        Ok(partials
            .chunks_exact(2)
            .fold([0.0, 0.0], |acc, w| [acc[0] + w[0], acc[1] + w[1]]))
    }

    /// `⟨ψ|P|ψ⟩` before the imaginary residue is dropped, as
    /// `Statevector::string_bilinear`.
    fn bilinear(&mut self, string: &PauliString) -> Pass<Complex> {
        let partials = self.reduce(ShardReduction::Bilinear {
            x: string.x,
            z: string.z,
        })?;
        let total = partials
            .chunks_exact(2)
            .fold(Complex::ZERO, |acc, p| acc + Complex::new(p[0], p[1]));
        Ok(Complex::i_pow(string.y_count()) * total)
    }

    /// A reduction's partials on the in-process grains, in grain order, on
    /// the in-process layout.
    fn reduce(&mut self, reduction: ShardReduction) -> Pass<Vec<f64>> {
        self.unmap()?;
        self.flush()?;
        self.traffic.reductions += 1;
        let layout = self.layout;
        let run = self.run;
        let reach = match reduction {
            ShardReduction::Bilinear { x, .. } => usize::try_from(x).unwrap_or(0) >> layout.local(),
            _ => 0,
        };
        if layout.whole_grains() {
            if reach == 0 {
                let frames = self.each(Expect::Partials, |_| {
                    (
                        Message::ShardReduce {
                            run,
                            reduction,
                            partner: None,
                        },
                        Vec::new(),
                    )
                })?;
                return Ok(frames.into_iter().flat_map(|f| f.payload).collect());
            }
            if self.linked {
                let ranks: Vec<usize> = (0..layout.shards()).collect();
                let frames = self.some(&ranks, Expect::Partials, |rank| {
                    (
                        Message::ShardPeerReduce {
                            run,
                            reduction,
                            partner: (rank ^ reach) as u64,
                        },
                        Vec::new(),
                    )
                })?;
                self.traffic.amplitudes_peer += (layout.shards() * layout.shard_len()) as u64;
                return Ok(frames.into_iter().flat_map(|f| f.payload).collect());
            }
            let mut out = Vec::new();
            for rank in 0..layout.shards() {
                let partner = rank ^ reach;
                let shard = self.fetch(partner, 0)?;
                let message = Message::ShardReduce {
                    run,
                    reduction,
                    partner: Some(partner as u64),
                };
                self.traffic.amplitudes_out += shard.len() as u64 / 2;
                out.extend(self.call(rank, &message, &shard, Expect::Partials)?.payload);
            }
            return Ok(out);
        }
        // Shards smaller than a grain: assemble each grain here.
        let total = 1usize << layout.qubits;
        let grain = REDUCTION_GRAIN.min(total);
        let per = grain / layout.shard_len();
        let mut out = Vec::new();
        for g in 0..total / grain {
            self.ctx.check_cancelled()?;
            let chunk = self.gather(g * per..(g + 1) * per)?;
            match reduction {
                ShardReduction::Norm => out.push(shard::norm_grain(&chunk)),
                ShardReduction::Weights { qubit } => {
                    out.extend(shard::weights_grain(&chunk, g * grain, index(qubit)?));
                }
                ShardReduction::Bilinear { x, z } => {
                    let (x, z) = (index(x)?, index(z)?);
                    let pg = g ^ (x / grain);
                    let other = if pg == g {
                        None
                    } else {
                        Some(self.gather(pg * per..(pg + 1) * per)?)
                    };
                    let partner = other.as_deref().unwrap_or(&chunk);
                    let p = shard::bilinear_grain(&chunk, g * grain, partner, pg * grain, x, z);
                    out.extend([p.re, p.im]);
                }
            }
        }
        Ok(out)
    }

    fn malformed(&self, rank: usize, message: String) -> Stop {
        match self.hosts[rank] {
            Host::Remote(index) => Stop::Lost(vec![(index, message)]),
            Host::Local(_) => Stop::Failed(local_failure(message)),
        }
    }

    /// One request to one host, and its reply.
    fn call(
        &mut self,
        rank: usize,
        message: &Message,
        payload: &[f64],
        expect: Expect,
    ) -> Pass<Frame> {
        let posted = self.post(rank, message.clone(), payload)?;
        let mut cancelled = Vec::new();
        self.collect(posted, expect, &mut cancelled)
            .map_err(|stop| match stop {
                Stop::Cancelled(_) => Stop::Cancelled(cancelled),
                other => other,
            })
    }

    /// One request to the worker at link `index`, whichever shard it holds,
    /// and its reply, which names run `run`.
    fn call_link(
        &mut self,
        index: usize,
        (message, payload): (&Message, &[f64]),
        expect: Expect,
        run: u64,
    ) -> Pass<Frame> {
        let posted = self.post_link(index, message, payload)?;
        let mut cancelled = Vec::new();
        self.collect_run(posted, expect, run, &mut cancelled)
            .map_err(|stop| match stop {
                Stop::Cancelled(_) => Stop::Cancelled(cancelled),
                other => other,
            })
    }

    /// One request per host — `make(rank)` — sent to all before any reply is
    /// read; replies in rank order.
    fn each(
        &mut self,
        expect: Expect,
        make: impl Fn(usize) -> (Message, Vec<f64>),
    ) -> Pass<Vec<Frame>> {
        let ranks: Vec<usize> = (0..self.hosts.len()).collect();
        self.some(&ranks, expect, make)
    }

    /// One request per host of `ranks` — `make(rank)` — sent to all before
    /// any reply is read, so the workers compute at once; replies in the
    /// order of `ranks`. A failure does not leave another worker out of step:
    /// every reply posted is read before the pass stops.
    fn some(
        &mut self,
        ranks: &[usize],
        expect: Expect,
        make: impl Fn(usize) -> (Message, Vec<f64>),
    ) -> Pass<Vec<Frame>> {
        let mut lost = Vec::new();
        let mut posted = Vec::with_capacity(ranks.len());
        for &rank in ranks {
            let (message, payload) = make(rank);
            match self.post(rank, message, &payload) {
                Ok(p) => posted.push(Some(p)),
                Err(Stop::Lost(mut l)) => {
                    lost.append(&mut l);
                    posted.push(None);
                }
                Err(other) => return Err(other),
            }
        }
        let mut frames = Vec::with_capacity(posted.len());
        let mut pending: Vec<usize> = posted
            .iter()
            .filter_map(|p| match p {
                Some(Posted::Waiting(index)) => Some(*index),
                _ => None,
            })
            .collect();
        let mut failed = None;
        for p in posted {
            let Some(p) = p else { continue };
            if let Posted::Waiting(index) = p {
                pending.retain(|&i| i != index);
            }
            match self.collect(p, expect, &mut pending) {
                Ok(frame) => frames.push(frame),
                Err(Stop::Lost(mut l)) => lost.append(&mut l),
                Err(Stop::Cancelled(_)) => return Err(Stop::Cancelled(pending)),
                Err(other) => failed = failed.or(Some(other)),
            }
        }
        if let Some(stop) = failed {
            return Err(stop);
        }
        if lost.is_empty() {
            Ok(frames)
        } else {
            Err(Stop::Lost(lost))
        }
    }

    /// Send a request, or answer it here for the coordinator's own shard.
    fn post(&mut self, rank: usize, message: Message, payload: &[f64]) -> Pass<Posted> {
        match &mut self.hosts[rank] {
            Host::Local(station) => match station.serve(self.ctx, message, payload) {
                Some(Ok((message, payload))) => Ok(Posted::Ready(Frame { message, payload })),
                Some(Err(m)) => Err(Stop::Failed(local_failure(m))),
                None => Ok(Posted::Ready(Frame {
                    message: Message::ShardDone { run: self.run },
                    payload: Vec::new(),
                })),
            },
            Host::Remote(index) => {
                let index = *index;
                self.post_link(index, &message, payload)
            }
        }
    }

    fn post_link(&mut self, index: usize, message: &Message, payload: &[f64]) -> Pass<Posted> {
        let link = self.session.links[index]
            .as_mut()
            .ok_or_else(|| Stop::Lost(vec![(index, "the link was already closed".into())]))?;
        write_frame(&mut link.stream, message, payload)
            .map_err(|e| Stop::Lost(vec![(index, format!("sending a request: {e}"))]))?;
        self.traffic.bytes_out += frame_len(message, payload);
        Ok(Posted::Waiting(index))
    }

    /// The reply to a posted request, checked. `in_flight` collects the link
    /// itself on cancellation, besides those the caller already holds.
    fn collect(
        &mut self,
        posted: Posted,
        expect: Expect,
        in_flight: &mut Vec<usize>,
    ) -> Pass<Frame> {
        self.collect_run(posted, expect, self.run, in_flight)
    }

    /// [`Self::collect`] of a reply that names run `run`.
    fn collect_run(
        &mut self,
        posted: Posted,
        expect: Expect,
        run: u64,
        in_flight: &mut Vec<usize>,
    ) -> Pass<Frame> {
        let (frame, index) = match posted {
            Posted::Ready(frame) => (frame, None),
            Posted::Waiting(index) => {
                let timeouts = self.session.timeouts;
                let ctx = self.ctx;
                let stop = || ctx.cancel_token().is_cancelled();
                let watch = Watch {
                    silence: Some(timeouts.silence),
                    stop: &stop,
                };
                let link = self.session.links[index].as_mut().ok_or_else(|| {
                    Stop::Lost(vec![(index, "the link was already closed".into())])
                })?;
                match await_reply(&mut link.stream, &watch) {
                    Ok(frame) => {
                        self.traffic.bytes_in += frame_len(&frame.message, &frame.payload);
                        (frame, Some(index))
                    }
                    Err(WireError::Stopped) => {
                        in_flight.push(index);
                        return Err(Stop::Cancelled(Vec::new()));
                    }
                    Err(e) => return Err(Stop::Lost(vec![(index, e.to_string())])),
                }
            }
        };
        let ok = match (&frame.message, expect) {
            (Message::ShardDone { run: r }, Expect::Done)
            | (Message::ShardData { run: r }, Expect::Data)
            | (Message::ShardPartials { run: r }, Expect::Partials)
            | (Message::ShardPeerAddress { run: r, .. }, Expect::Address) => *r == run,
            _ => false,
        };
        if ok {
            return Ok(frame);
        }
        if let Message::ShardPeerLost { rank, reason, .. } = &frame.message
            && let Some(Host::Remote(partner)) =
                usize::try_from(*rank).ok().and_then(|r| self.hosts.get(r))
        {
            return Err(Stop::Lost(vec![(
                *partner,
                format!("its link to another worker broke: {reason}"),
            )]));
        }
        let reason = match &frame.message {
            Message::Failed { message } => format!("the worker failed: {message}"),
            other => unexpected(other),
        };
        Err(match index {
            Some(index) => Stop::Lost(vec![(index, reason)]),
            None => Stop::Failed(local_failure(format!("the coordinator's shard: {reason}"))),
        })
    }
}

/// A qubit or mask of a reduction as an index; the reductions are built
/// from `usize` values, so this never fails on the coordinator.
fn index(v: u64) -> Pass<usize> {
    usize::try_from(v).map_err(|e| {
        Stop::Failed(QError::InvalidInput {
            field: "dist.statevector".into(),
            message: e.to_string(),
        })
    })
}

fn local_failure(message: String) -> QError {
    QError::Internal {
        location: "qemicore_dist::statevector (the coordinator's own shard)".into(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::holder::{Op, complex, pairs};
    use super::*;

    #[test]
    fn powers_of_two_round_down() {
        let got: Vec<usize> = (0..10).map(prev_power_of_two).collect();
        assert_eq!(got, [0, 1, 2, 2, 4, 4, 4, 4, 8, 8]);
    }

    /// Every kernel shape and the rotation cross the wire bit for bit.
    #[test]
    fn ops_round_trip_through_their_wire_form() {
        let mut steps: Vec<Op> = Vec::new();
        for (gate, qubits) in [
            (qemicore_qir::circuit::Gate::H, vec![3]),
            (qemicore_qir::circuit::Gate::Rz(0.1), vec![0]),
            (qemicore_qir::circuit::Gate::T, vec![2]),
            (qemicore_qir::circuit::Gate::Ccx, vec![0, 1, 4]),
            (qemicore_qir::circuit::Gate::Swap, vec![1, 4]),
        ] {
            for step in shard::lower(gate, &qubits, 5).expect("lower") {
                steps.push(Op::Step(step));
            }
        }
        steps.push(Op::Rotate(Complex::new(0.6, -0.8)));
        let mut values = Vec::new();
        let wire: Vec<_> = steps.iter().map(|op| op.encode(&mut values)).collect();
        let mut rest = values.as_slice();
        for (w, op) in wire.into_iter().zip(&steps) {
            assert_eq!(&Op::decode(w, &mut rest).expect("decode"), op);
        }
        assert!(rest.is_empty());
        let z = [
            Complex::new(1e-300, -0.0),
            Complex::new(f64::MIN_POSITIVE, 3.5),
        ];
        let back = complex(&pairs(&z)).expect("pairs");
        for (a, b) in back.iter().zip(&z) {
            assert_eq!(a.re.to_bits(), b.re.to_bits());
            assert_eq!(a.im.to_bits(), b.im.to_bits());
        }
        assert!(complex(&[1.0]).is_err());
    }

    #[test]
    fn a_zero_window_or_interval_is_refused() {
        for options in [
            ShardOptions {
                remap: Some(0),
                ..ShardOptions::default()
            },
            ShardOptions {
                checkpoint_every: Some(0),
                ..ShardOptions::default()
            },
        ] {
            assert!(options.check().is_err());
        }
        assert!(ShardOptions::default().check().is_ok());
    }
}
