//! Dense statevector simulation of a logical circuit.
//!
//! The state of `n` qubits is held as all `2^n` complex amplitudes and every
//! instruction of the circuit is applied to it exactly, to floating-point
//! rounding. This is the reference simulator: the stabilizer and
//! matrix-product backends are validated against it, and it is itself
//! validated against the exact Pauli matrices of `qemicore_ops`.
//!
//! # Conventions
//!
//! Qubit `j` is bit `j` of the amplitude index, least significant first, as in
//! `qemicore_ops` and `qemicore_qir`. Rotations are `exp(-iθP/2)`. The
//! circuit's global phase is applied, so the returned amplitudes are those of
//! the operator the circuit denotes and not merely of its measurement
//! statistics.
//!
//! # Measurement and the seed
//!
//! `Measure` and `Reset` each consume exactly one draw of the stream described
//! in [`crate::rng`], in instruction order, whether or not the outcome was
//! certain. A measurement reads `1` when `r·(p₀ + p₁) < p₁` for the draw `r`,
//! and the surviving half of the state is rescaled so that the squared norm it
//! had before the measurement is the squared norm it has after: collapse does
//! not quietly repair rounding drift in the norm. `Reset` is a measurement
//! followed by an `X` when the outcome was `1`.
//!
//! # Parallelism, determinism and what "SIMD" means here
//!
//! The workspace forbids `unsafe`, and stable Rust has no portable vector
//! type, so there are no vector intrinsics in this file. Each kernel shape —
//! a dense 2×2 matrix, a diagonal, a phase on one half, an exchange — is a
//! type implementing one pair update, and every sweep is compiled once per
//! shape with that update inlined into its loop. The array is cut into
//! `chunks_exact` blocks of `2^(t+1)` amplitudes for target `t`; from
//! `t = 2` up each block's two halves are zipped, and at `t = 0` and `t = 1`,
//! where the halves are one or two amplitudes long, the blocks are walked as
//! fixed-size arrays (`as_chunks_mut`). None of these loops carries a bounds
//! check or index arithmetic.
//!
//! **Whether that vectorises was checked, and it does not.** On
//! aarch64-apple-darwin (the release profile: `opt-level = 3`, thin LTO, one
//! codegen unit), the assembly of this crate (`cargo rustc --release -p
//! qemicore-sim --lib -- --emit asm`) holds no two-wide `f64` arithmetic in
//! any kernel: LLVM compiles the interleaved `(re, im)` complex products to
//! scalar `fmul`/`fadd`, unrolled, and declined both a lane-pair form of the
//! product and a four-amplitude de-interleaved form, which were tried and
//! removed. The exchange kernels (`X`, `Cx`, `Swap`) move memory through
//! `swap_with_slice` and involve no arithmetic. The measured rates are in
//! `examples/gate_throughput.rs`; nothing here claims a speed-up from vector
//! instructions.
//!
//! At and above [`PARALLEL_THRESHOLD_QUBITS`] the blocks are handed to rayon,
//! one parallel region a gate whatever its target. Every block is written by
//! exactly one task and no task reads another's block, so the amplitudes are
//! bitwise identical at every thread count.
//! Reductions — a measurement probability, an expectation value, an inner
//! product — are summed in grains of a fixed size whose partial sums are
//! collected into an indexed buffer and folded serially, so they
//! too are bitwise independent of the thread count and of whether the
//! parallel path was taken.
//!
//! # Runs of gates, a cache-sized group at a time
//!
//! One sweep of the whole register a gate is limited by memory traffic, not
//! arithmetic, once the register outgrows the cache, and threads then add
//! little. [`evolve`] therefore queues consecutive gates on a register of
//! more than [`Options::local_qubits`] qubits and applies the queue as a
//! run: the register is cut into *groups* of at most `2^local_qubits`
//! amplitudes, each group is brought through every gate of the run while it
//! is in cache, and separate groups go to separate threads. A group is the
//! low qubits — one contiguous piece of memory — together with up to four
//! higher qubits that the run's gates pair amplitudes across, for which it
//! holds one piece for every setting; a diagonal gate pairs nothing and
//! never needs its target in the group. A gate that does not fit beside the
//! queue, a measurement, a reset and the end of the circuit apply the queue
//! first. Gates are neither merged nor reordered: each amplitude meets the
//! same updates in the same order with the same arithmetic as it does one
//! sweep at a time, so the result is the same to the bit, and
//! `local_qubits: 0` is the same computation done one sweep a gate.
//! [`Statevector::apply_gate`] always sweeps once.
//!
//! # Limits
//!
//! [`MAX_QUBITS`] qubits, and sixteen bytes an amplitude admitted against the
//! context's memory budget before anything is allocated.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::rng::SplitMix64;

/// Largest register this backend holds: `2^30` amplitudes is 16 GiB.
pub const MAX_QUBITS: usize = 30;

/// Registers of at least this many qubits apply gates through rayon.
pub const PARALLEL_THRESHOLD_QUBITS: usize = 17;

/// Largest deviation of a squared norm from one that
/// [`Statevector::from_amplitudes`] accepts.
pub const NORM_TOLERANCE: f64 = 1e-10;

/// Amplitudes per partial sum of a reduction.
///
/// A constant, never derived from the thread count: the grain decides the
/// order in which a reduction adds, so it must not depend on the machine.
const GRAIN: usize = 1 << 12;

/// Amplitudes between two kept running sums of [`Statevector::sample`].
///
/// A constant: the sums are the serial running sum whatever the stretch, so
/// it decides the table's size and a shot's walk and never a sampled index.
const SAMPLE_GRAIN: usize = 64;

/// Amplitudes per parallel task of a gate sweep.
///
/// A gate writes every amplitude from that amplitude's own pair, so this
/// grain decides only how the work is cut and never a bit of the result.
const APPLY_GRAIN: usize = 1 << 14;

/// Qubits of a cache-sized group: [`evolve`] applies a run of consecutive
/// gates to `2^LOCAL_QUBITS` amplitudes at a time (1 MiB) on registers larger
/// than that.
pub const LOCAL_QUBITS: usize = 16;

/// Most qubits above the contiguous part of a group that one run of gates
/// may mix: a group is at most `2^MAX_HIGH_QUBITS` separate pieces. Longer
/// runs with more and shorter pieces were measured slower.
const MAX_HIGH_QUBITS: usize = 4;

/// Smallest contiguous piece of a group, in qubits; a `local_qubits` below
/// this plus one turns grouping off.
const MIN_LOW_QUBITS: usize = 2;

/// Most kernel applications queued before a run is applied, so that a
/// cancellation is never further away than this many sweeps of one group.
const MAX_RUN_STEPS: usize = 1 << 12;

/// How a run is seeded and scheduled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// Seed of the measurement stream; `None` takes `Ctx::seed`.
    pub seed: Option<u64>,
    /// Registers of at least this many qubits apply gates in parallel.
    /// `usize::MAX` forces the serial path and `0` the parallel one; the
    /// amplitudes are bitwise the same either way.
    pub parallel_threshold_qubits: usize,
    /// Registers of more than this many qubits apply runs of consecutive
    /// gates group by group, `2^local_qubits` amplitudes at a time, instead
    /// of sweeping the whole register once a gate. `0` sweeps once a gate at
    /// every size; the amplitudes are bitwise the same either way.
    pub local_qubits: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: None,
            parallel_threshold_qubits: PARALLEL_THRESHOLD_QUBITS,
            local_qubits: LOCAL_QUBITS,
        }
    }
}

/// What a run returns.
#[derive(Debug, Clone)]
pub struct Output {
    /// The final state, global phase applied.
    pub state: Statevector,
    /// The classical register; a bit never written reads `false`.
    pub clbits: Vec<bool>,
    /// Number of `Measure` instructions executed.
    pub measurements: usize,
    /// Number of `Reset` instructions executed.
    pub resets: usize,
}

/// The `2^n` amplitudes of an `n`-qubit pure state.
#[derive(Debug, Clone)]
pub struct Statevector {
    qubits: usize,
    amplitudes: Vec<Complex>,
    parallel: bool,
}

pub mod shard;

/// The action of a gate on the pair of amplitudes that differ in its target.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kernel {
    /// A general 2×2 matrix, row-major.
    Matrix([Complex; 4]),
    /// `diag(d0, d1)`.
    Diagonal(Complex, Complex),
    /// `diag(1, d1)`: the half with the target at `0` is not touched.
    Phase(Complex),
    /// `X`: the two halves are exchanged, with no arithmetic.
    Flip,
}

impl Kernel {
    /// The kernel of a one-qubit gate.
    fn of(gate: Gate) -> Option<Self> {
        let m = gate.matrix()?;
        Some(match gate {
            Gate::X => Self::Flip,
            Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Phase(_) => {
                Self::Phase(m[3])
            }
            Gate::Rz(_) => Self::Diagonal(m[0], m[3]),
            _ => Self::Matrix(m),
        })
    }
}

/// One kernel shape as a type, so that every sweep below is compiled once per
/// shape with the arithmetic inlined into its loop and no dispatch inside it.
trait PairOp: Sync {
    /// Update one pair: `a` has the target bit clear, `b` has it set.
    fn pair(&self, a: &mut Complex, b: &mut Complex);

    /// Update matching runs of the two halves of a block.
    ///
    /// The default zips two slices of equal length and indexes nothing, so
    /// the loop carries no bounds checks and no index arithmetic.
    #[inline]
    fn halves(&self, lo: &mut [Complex], hi: &mut [Complex]) {
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            self.pair(a, b);
        }
    }
}

struct Dense([Complex; 4]);

impl PairOp for Dense {
    #[inline]
    fn pair(&self, a: &mut Complex, b: &mut Complex) {
        let [m00, m01, m10, m11] = self.0;
        let (p, q) = (*a, *b);
        *a = m00 * p + m01 * q;
        *b = m10 * p + m11 * q;
    }

    #[inline]
    fn halves(&self, lo: &mut [Complex], hi: &mut [Complex]) {
        // The matrix in locals, so the loop holds it in registers.
        let [m00, m01, m10, m11] = self.0;
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let (p, q) = (*a, *b);
            *a = m00 * p + m01 * q;
            *b = m10 * p + m11 * q;
        }
    }
}

struct Diagonal(Complex, Complex);

impl PairOp for Diagonal {
    #[inline]
    fn pair(&self, a: &mut Complex, b: &mut Complex) {
        *a = self.0 * *a;
        *b = self.1 * *b;
    }

    #[inline]
    fn halves(&self, lo: &mut [Complex], hi: &mut [Complex]) {
        // One stream at a time: each loop reads and writes one contiguous run.
        let (d0, d1) = (self.0, self.1);
        for a in lo.iter_mut() {
            *a = d0 * *a;
        }
        for b in hi.iter_mut() {
            *b = d1 * *b;
        }
    }
}

struct Phase(Complex);

impl PairOp for Phase {
    #[inline]
    fn pair(&self, _: &mut Complex, b: &mut Complex) {
        *b = self.0 * *b;
    }

    #[inline]
    fn halves(&self, _: &mut [Complex], hi: &mut [Complex]) {
        for b in hi.iter_mut() {
            *b = self.0 * *b;
        }
    }
}

struct Flip;

impl PairOp for Flip {
    #[inline]
    fn pair(&self, a: &mut Complex, b: &mut Complex) {
        std::mem::swap(a, b);
    }

    #[inline]
    fn halves(&self, lo: &mut [Complex], hi: &mut [Complex]) {
        lo.swap_with_slice(hi);
    }
}

/// Apply `op` to every pair of `chunk`, a run of whole blocks of `2^(target+1)`
/// amplitudes.
///
/// The two lowest targets have pairs that sit inside one or two adjacent
/// complex numbers, where a block of two halves would be a loop of length one
/// or two per call; they are walked as fixed-size arrays instead
/// (`as_chunks_mut`), whose length the compiler knows. From target 2 up the
/// halves are long enough to be zipped.
#[inline]
fn blocks<O: PairOp>(chunk: &mut [Complex], target: usize, op: &O) {
    match target {
        0 => {
            for pair in chunk.as_chunks_mut::<2>().0 {
                let [a, b] = pair;
                op.pair(a, b);
            }
        }
        1 => {
            for quad in chunk.as_chunks_mut::<4>().0 {
                let [a0, a1, b0, b1] = quad;
                op.pair(a0, b0);
                op.pair(a1, b1);
            }
        }
        _ => {
            let half = 1usize << target;
            for block in chunk.chunks_exact_mut(half << 1) {
                let (lo, hi) = block.split_at_mut(half);
                op.halves(lo, hi);
            }
        }
    }
}

/// Apply `op` to one pair of halves, on the indices whose control bits are
/// all set.
///
/// `offset` is the amplitude index of `lo[0]`. Both slices have a power-of-two
/// length that divides `offset`, so within an aligned run of `2^c` indices —
/// `c` the lowest control — every control bit is constant and one test decides
/// the whole run.
#[inline]
fn controlled_pairs<O: PairOp>(
    lo: &mut [Complex],
    hi: &mut [Complex],
    offset: usize,
    controls: usize,
    op: &O,
) {
    if controls == 0 {
        op.halves(lo, hi);
        return;
    }
    let run = (1usize << controls.trailing_zeros()).min(lo.len());
    for (r, (l, h)) in lo
        .chunks_exact_mut(run)
        .zip(hi.chunks_exact_mut(run))
        .enumerate()
    {
        if (offset + r * run) & controls == controls {
            op.halves(l, h);
        }
    }
}

/// Apply `op` to qubit `target` of `amplitudes`, a run of whole blocks of
/// `2^(target+1)` amplitudes that starts at amplitude index `offset`, under
/// `controls`, on the calling thread.
#[inline]
fn serial_sweep<O: PairOp>(
    amplitudes: &mut [Complex],
    offset: usize,
    target: usize,
    controls: usize,
    op: &O,
) {
    if controls == 0 {
        blocks(amplitudes, target, op);
        return;
    }
    let half = 1usize << target;
    let block = half << 1;
    for (b, chunk) in amplitudes.chunks_exact_mut(block).enumerate() {
        let (lo, hi) = chunk.split_at_mut(half);
        controlled_pairs(lo, hi, offset + b * block, controls, op);
    }
}

/// Apply `op` to qubit `target` of the whole array, under `controls`.
///
/// Every amplitude is written by exactly one task and with the same
/// arithmetic whichever branch runs it, so the result is bitwise independent
/// of the path and of the thread count.
fn sweep<O: PairOp>(
    amplitudes: &mut [Complex],
    target: usize,
    controls: usize,
    op: &O,
    parallel: bool,
) {
    let half = 1usize << target;
    let block = half << 1;
    if !parallel {
        serial_sweep(amplitudes, 0, target, controls, op);
    } else if block <= APPLY_GRAIN {
        // Many whole blocks per task.
        amplitudes
            .par_chunks_mut(APPLY_GRAIN)
            .enumerate()
            .for_each(|(g, grain)| serial_sweep(grain, g * APPLY_GRAIN, target, controls, op));
    } else {
        // A block is larger than a task: the blocks are one parallel loop and
        // each block's two halves, cut into matching grains, a nested one, so
        // a gate is one parallel region whatever its target.
        amplitudes
            .par_chunks_mut(block)
            .enumerate()
            .for_each(|(b, chunk)| {
                let (lo, hi) = chunk.split_at_mut(half);
                lo.par_chunks_mut(APPLY_GRAIN)
                    .zip(hi.par_chunks_mut(APPLY_GRAIN))
                    .enumerate()
                    .for_each(|(g, (l, h))| {
                        controlled_pairs(l, h, b * block + g * APPLY_GRAIN, controls, op);
                    });
            });
    }
}

/// Exchange the quarter of `lo` and `hi` that `Swap` exchanges.
///
/// `lo` and `hi` are matching runs of the two halves of a block of the
/// higher operand, each a whole number of blocks of `2^(low+1)` amplitudes:
/// the amplitudes with the higher bit clear and the lower set change places
/// with those with the higher set and the lower clear.
#[inline]
fn exchange_quarters(lo: &mut [Complex], hi: &mut [Complex], low: usize) {
    let quarter = 1usize << low;
    for (l, h) in lo
        .chunks_exact_mut(quarter << 1)
        .zip(hi.chunks_exact_mut(quarter << 1))
    {
        let (_, set) = l.split_at_mut(quarter);
        let (clear, _) = h.split_at_mut(quarter);
        set.swap_with_slice(clear);
    }
}

/// `Swap` of qubits `a` and `b` in one sweep.
///
/// A permutation of the amplitudes with no arithmetic, so it leaves exactly
/// the bits the three controlled exchanges of [`lower`] leave.
fn exchange(amplitudes: &mut [Complex], a: usize, b: usize, parallel: bool) {
    let (low, high) = (a.min(b), a.max(b));
    let half = 1usize << high;
    let block = half << 1;
    let whole = |chunk: &mut [Complex]| {
        for pair in chunk.chunks_exact_mut(block) {
            let (lo, hi) = pair.split_at_mut(half);
            exchange_quarters(lo, hi, low);
        }
    };
    if !parallel {
        whole(amplitudes);
    } else if block <= APPLY_GRAIN {
        amplitudes.par_chunks_mut(APPLY_GRAIN).for_each(whole);
    } else {
        // `2^(low+1)` divides the grain or is a multiple of it, and both
        // divide a half.
        let grain = APPLY_GRAIN.max(2 << low);
        amplitudes.par_chunks_mut(block).for_each(|pair| {
            let (lo, hi) = pair.split_at_mut(half);
            lo.par_chunks_mut(grain)
                .zip(hi.par_chunks_mut(grain))
                .for_each(|(l, h)| exchange_quarters(l, h, low));
        });
    }
}

/// Apply `kernel` to qubit `target` of the whole array, under `controls`.
fn apply_kernel(
    amplitudes: &mut [Complex],
    target: usize,
    controls: usize,
    kernel: &Kernel,
    parallel: bool,
) {
    match *kernel {
        Kernel::Matrix(m) => sweep(amplitudes, target, controls, &Dense(m), parallel),
        Kernel::Diagonal(d0, d1) => {
            sweep(amplitudes, target, controls, &Diagonal(d0, d1), parallel);
        }
        Kernel::Phase(d1) => sweep(amplitudes, target, controls, &Phase(d1), parallel),
        Kernel::Flip => sweep(amplitudes, target, controls, &Flip, parallel),
    }
}

/// Multiply by `factor` the amplitudes of `piece` whose control bits are all
/// set. `piece` starts at amplitude index `offset`, which its power-of-two
/// length divides.
#[inline]
fn scale_runs(piece: &mut [Complex], offset: usize, controls: usize, factor: Complex) {
    if controls == 0 {
        for z in piece.iter_mut() {
            *z = factor * *z;
        }
        return;
    }
    let run = (1usize << controls.trailing_zeros()).min(piece.len());
    for (r, chunk) in piece.chunks_exact_mut(run).enumerate() {
        if (offset + r * run) & controls == controls {
            for z in chunk.iter_mut() {
                *z = factor * *z;
            }
        }
    }
}

/// A contiguous piece of the register and the amplitude index it starts at.
type Piece<'a> = (usize, &'a mut [Complex]);

/// A run of consecutive kernel applications, applied group by group.
///
/// A *group* is the set of amplitudes that the run's applications can mix
/// with one another: `2^k` contiguous pieces of `2^low` amplitudes, one for
/// every setting of the `k` qubits of `mixing` at or above `low`, with every
/// other qubit above `low` fixed. Each group is brought through the whole run
/// before the next is touched, so a run costs one pass over memory instead of
/// one a gate, and separate groups go to separate threads. Each amplitude
/// still meets the same applications in the same order with the same
/// arithmetic as it does one sweep at a time, so the bits are the same.
struct Run {
    steps: Vec<Application>,
    /// Targets of the applications that pair two amplitudes (a dense matrix
    /// or an exchange). A diagonal's target is not here: it pairs nothing.
    mixing: usize,
    /// Qubits a group may span.
    local: usize,
}

impl Run {
    const fn new(local: usize) -> Self {
        Self {
            steps: Vec::new(),
            mixing: 0,
            local,
        }
    }

    /// The largest contiguous piece, in qubits, with which a group holding
    /// every qubit of `mixing` spans at most `local` qubits; `None` when
    /// there is none of at least `local - MAX_HIGH_QUBITS` qubits.
    fn low_for(&self, mixing: usize) -> Option<usize> {
        let floor = self
            .local
            .saturating_sub(MAX_HIGH_QUBITS)
            .max(MIN_LOW_QUBITS);
        (floor..=self.local)
            .rev()
            .find(|&low| low + (mixing >> low).count_ones() as usize <= self.local)
    }

    /// Whether `step` can join the run without the group outgrowing `local`.
    fn admits(&self, step: &Application) -> bool {
        self.steps.len() < MAX_RUN_STEPS && self.low_for(self.mixing | mixes(step)).is_some()
    }

    fn push(&mut self, step: Application) {
        self.mixing |= mixes(&step);
        self.steps.push(step);
    }

    /// Apply the queued steps to `amplitudes`, a register of `qubits` qubits,
    /// and empty the queue.
    fn flush(&mut self, amplitudes: &mut [Complex], qubits: usize, parallel: bool) {
        match self.steps.as_slice() {
            [] => {}
            [(target, controls, kernel)] => {
                apply_kernel(amplitudes, *target, *controls, kernel, parallel);
            }
            _ => {
                // One application always fits, so a queue of several does.
                let low = self.low_for(self.mixing).unwrap_or(MIN_LOW_QUBITS);
                self.descend(vec![(0, amplitudes)], qubits, low, parallel);
            }
        }
        self.steps.clear();
        self.mixing = 0;
    }

    /// Split `pieces`, each of `2^bits` amplitudes, down to groups of pieces
    /// of `2^low` and run the steps on every group.
    ///
    /// A qubit the run mixes doubles the pieces of the group; any other
    /// halves the group into two that share nothing and may run apart.
    fn descend(&self, pieces: Vec<Piece<'_>>, bits: usize, low: usize, parallel: bool) {
        if bits == low {
            self.apply(pieces, low);
            return;
        }
        let half = 1usize << (bits - 1);
        let mut clear = Vec::with_capacity(pieces.len() * 2);
        let mut set = Vec::with_capacity(pieces.len());
        for (offset, piece) in pieces {
            let (lo, hi) = piece.split_at_mut(half);
            clear.push((offset, lo));
            set.push((offset + half, hi));
        }
        if self.mixing & half != 0 {
            // Clear pieces first: the qubit split last is the top bit of a
            // piece's position in the group.
            clear.append(&mut set);
            self.descend(clear, bits - 1, low, parallel);
        } else if parallel {
            rayon::join(
                || self.descend(clear, bits - 1, low, parallel),
                || self.descend(set, bits - 1, low, parallel),
            );
        } else {
            self.descend(clear, bits - 1, low, parallel);
            self.descend(set, bits - 1, low, parallel);
        }
    }

    /// Run every step on one group.
    fn apply(&self, mut group: Vec<Piece<'_>>, low: usize) {
        for &(target, controls, kernel) in &self.steps {
            match kernel {
                Kernel::Matrix(m) => self.mix(&mut group, low, target, controls, &Dense(m)),
                Kernel::Flip => self.mix(&mut group, low, target, controls, &Flip),
                Kernel::Diagonal(d0, d1) if target < low => {
                    for (offset, piece) in &mut group {
                        serial_sweep(piece, *offset, target, controls, &Diagonal(d0, d1));
                    }
                }
                Kernel::Phase(d1) if target < low => {
                    for (offset, piece) in &mut group {
                        serial_sweep(piece, *offset, target, controls, &Phase(d1));
                    }
                }
                // The target bit is one value over a whole piece, which is
                // then scaled by the entry of the diagonal for that value.
                Kernel::Diagonal(d0, d1) => {
                    for (offset, piece) in &mut group {
                        let factor = if (*offset >> target) & 1 == 1 { d1 } else { d0 };
                        scale_runs(piece, *offset, controls, factor);
                    }
                }
                Kernel::Phase(d1) => {
                    for (offset, piece) in &mut group {
                        if (*offset >> target) & 1 == 1 {
                            scale_runs(piece, *offset, controls, d1);
                        }
                    }
                }
            }
        }
    }

    /// One pairing application on one group.
    fn mix<O: PairOp>(
        &self,
        group: &mut [Piece<'_>],
        low: usize,
        target: usize,
        controls: usize,
        op: &O,
    ) {
        if target < low {
            for (offset, piece) in group.iter_mut() {
                serial_sweep(piece, *offset, target, controls, op);
            }
            return;
        }
        // The pieces that differ in the target are `stride` apart in the
        // group: one position bit for every mixed qubit above it.
        let stride = 1usize << (self.mixing >> (target + 1)).count_ones();
        for pairs in group.chunks_exact_mut(stride << 1) {
            let (clear, set) = pairs.split_at_mut(stride);
            for ((offset, lo), (_, hi)) in clear.iter_mut().zip(set.iter_mut()) {
                controlled_pairs(lo, hi, *offset, controls, op);
            }
        }
    }
}

/// The target of `step` as a mask if the step pairs amplitudes, else zero.
const fn mixes(step: &Application) -> usize {
    match step.2 {
        Kernel::Matrix(_) | Kernel::Flip => 1 << step.0,
        Kernel::Diagonal(..) | Kernel::Phase(_) => 0,
    }
}

/// `(Σ|a|² over indices with the bit clear, Σ|a|² over indices with it set)`
/// for one grain starting at amplitude index `offset`.
fn weights(chunk: &[Complex], offset: usize, qubit: usize) -> [f64; 2] {
    let half = 1usize << qubit;
    let sum = |slice: &[Complex]| slice.iter().fold(0.0, |acc, z| acc + z.norm_sqr());
    if half >= chunk.len() {
        let s = sum(chunk);
        return if offset & half == 0 {
            [s, 0.0]
        } else {
            [0.0, s]
        };
    }
    let mut out = [0.0, 0.0];
    for pair in chunk.chunks(half << 1) {
        let (lo, hi) = pair.split_at(half);
        out[0] += sum(lo);
        out[1] += sum(hi);
    }
    out
}

/// One kernel application: `kernel` on `target`, under the control mask
/// `controls`.
type Application = (usize, usize, Kernel);

/// A gate as the kernel applications that implement it, in order: one for
/// every gate but `Swap`, which is three controlled exchanges.
#[derive(Debug, Clone, Copy)]
struct Lowered {
    applications: [Application; 3],
    len: usize,
}

impl Lowered {
    const fn one(target: usize, controls: usize, kernel: Kernel) -> Self {
        Self {
            applications: [(target, controls, kernel); 3],
            len: 1,
        }
    }

    fn applications(&self) -> &[Application] {
        &self.applications[..self.len]
    }
}

/// The operand and angle checks of [`Statevector::apply_gate`], for a register
/// of `register` qubits.
fn validate(gate: Gate, qubits: &[usize], register: usize) -> Result<()> {
    if qubits.len() != gate.arity() {
        return Err(invalid(
            "statevector.gate",
            format!(
                "{} takes {} qubits, {} given",
                gate.name(),
                gate.arity(),
                qubits.len()
            ),
        ));
    }
    for (i, &q) in qubits.iter().enumerate() {
        check_qubit(q, register)?;
        if qubits[..i].contains(&q) {
            return Err(invalid(
                "statevector.gate",
                format!("{} names qubit {q} twice", gate.name()),
            ));
        }
    }
    if gate.angle().is_some_and(|t| !t.is_finite()) {
        return Err(invalid(
            "statevector.gate",
            format!("{} has a non-finite angle", gate.name()),
        ));
    }
    Ok(())
}

/// The kernel applications of a validated gate.
fn lower(gate: Gate, qubits: &[usize]) -> Result<Lowered> {
    let minus_one = Complex::real(-1.0);
    Ok(match (gate, qubits) {
        (Gate::Cx, &[c, t]) => Lowered::one(t, 1 << c, Kernel::Flip),
        (Gate::Cy, &[c, t]) => {
            let y = [Complex::ZERO, -Complex::I, Complex::I, Complex::ZERO];
            Lowered::one(t, 1 << c, Kernel::Matrix(y))
        }
        (Gate::Cz, &[c, t]) => Lowered::one(t, 1 << c, Kernel::Phase(minus_one)),
        // Three controlled exchanges: permutations only, no arithmetic.
        (Gate::Swap, &[a, b]) => Lowered {
            applications: [
                (b, 1 << a, Kernel::Flip),
                (a, 1 << b, Kernel::Flip),
                (b, 1 << a, Kernel::Flip),
            ],
            len: 3,
        },
        (Gate::Ccx, &[c0, c1, t]) => Lowered::one(t, (1 << c0) | (1 << c1), Kernel::Flip),
        (Gate::Ccz, &[c0, c1, t]) => {
            Lowered::one(t, (1 << c0) | (1 << c1), Kernel::Phase(minus_one))
        }
        (one, &[t]) => {
            let kernel = Kernel::of(one).ok_or_else(|| QError::Internal {
                location: "qemicore_sim::statevector::apply_gate".into(),
                message: format!("{} has no one-qubit matrix", one.name()),
            })?;
            Lowered::one(t, 0, kernel)
        }
        (other, _) => {
            return Err(QError::Internal {
                location: "qemicore_sim::statevector::apply_gate".into(),
                message: format!("{} reached the dispatcher unvalidated", other.name()),
            });
        }
    })
}

/// The outcome a measurement reads and the kernel that collapses the state
/// onto it, from the two outcome weights and the draw.
fn collapse(p0: f64, p1: f64, draw: f64) -> Result<(bool, Kernel)> {
    let total = p0 + p1;
    let outcome = draw * total < p1;
    let kept = if outcome { p1 } else { p0 };
    if !(kept > 0.0 && total.is_finite()) {
        return Err(QError::Numeric {
            operation: "statevector::measure".into(),
            message: format!(
                "the state has weight {kept} on the outcome drawn out of a squared \
                 norm of {total}"
            ),
        });
    }
    let scale = Complex::real((total / kept).sqrt());
    let kernel = if outcome {
        Kernel::Diagonal(Complex::ZERO, scale)
    } else {
        Kernel::Diagonal(scale, Complex::ZERO)
    };
    Ok((outcome, kernel))
}

/// The factor `e^{iφ}` of a global phase, `None` for a phase of zero.
fn phase_factor(phase: f64) -> Result<Option<Complex>> {
    if !phase.is_finite() {
        return Err(invalid(
            "statevector.global_phase",
            format!("{phase} is not finite"),
        ));
    }
    if phase == 0.0 {
        return Ok(None);
    }
    let (s, c) = phase.sin_cos();
    Ok(Some(Complex::new(c, s)))
}

/// One grain's share of `Σ |aᵢ|²`.
fn norm_grain(chunk: &[Complex]) -> f64 {
    chunk.iter().fold(0.0, |acc, z| acc + z.norm_sqr())
}

/// One grain's share of `Σᵢ (-1)^{|i∧z|} conj(a_{i⊕x}) aᵢ`.
///
/// `chunk` starts at amplitude index `offset`; `partner` holds the amplitudes
/// from index `partner_offset` on and must contain every `i ⊕ x` the chunk
/// asks for. In process the partner is the whole register at offset zero.
fn bilinear_grain(
    chunk: &[Complex],
    offset: usize,
    partner: &[Complex],
    partner_offset: usize,
    x: usize,
    z: usize,
) -> Complex {
    let mut acc = Complex::ZERO;
    for (k, a) in chunk.iter().enumerate() {
        let i = offset + k;
        let term = partner[(i ^ x) - partner_offset].conj() * *a;
        if (i & z).count_ones().is_multiple_of(2) {
            acc += term;
        } else {
            acc = acc - term;
        }
    }
    acc
}

fn check_qubit(qubit: usize, register: usize) -> Result<()> {
    if qubit >= register {
        return Err(invalid(
            "statevector.qubit",
            format!("qubit {qubit} is outside a register of {register}"),
        ));
    }
    Ok(())
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn dimension(qubits: usize) -> Result<usize> {
    if qubits > MAX_QUBITS {
        return Err(QError::Unsupported {
            what: format!("a statevector on {qubits} qubits"),
            hint: Some(format!(
                "this backend stops at {MAX_QUBITS} qubits (16 GiB of amplitudes); a \
                 Clifford-only circuit runs on the stabilizer backend at any size, and a \
                 weakly entangled one on the matrix-product backend"
            )),
        });
    }
    Ok(1usize << qubits)
}

/// Bytes of `count` items of `each` bytes, saturating: the budget refuses a
/// saturated request exactly as it refuses a true one.
fn bytes_of(count: usize, each: usize) -> u64 {
    u64::try_from(count)
        .unwrap_or(u64::MAX)
        .saturating_mul(u64::try_from(each).unwrap_or(u64::MAX))
}

fn admit(ctx: &Ctx, bytes: u64) -> Result<()> {
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

impl Statevector {
    /// `|0…0⟩` on `qubits` qubits.
    ///
    /// The amplitudes are returned to the caller, so their sixteen bytes each
    /// are admitted against the budget and not held against it.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`]; [`QError::MemoryExceeded`].
    pub fn zero(ctx: &Ctx, qubits: usize) -> Result<Self> {
        Self::basis(ctx, qubits, 0)
    }

    /// The computational basis state `|index⟩`.
    ///
    /// # Errors
    /// As [`Self::zero`], and [`QError::InvalidInput`] for an index outside
    /// the register.
    pub fn basis(ctx: &Ctx, qubits: usize, index: usize) -> Result<Self> {
        let dim = dimension(qubits)?;
        if index >= dim {
            return Err(invalid(
                "statevector.index",
                format!("basis state {index} is outside a register of {qubits} qubits"),
            ));
        }
        admit(ctx, bytes_of(dim, size_of::<Complex>()))?;
        let mut amplitudes = vec![Complex::ZERO; dim];
        amplitudes[index] = Complex::ONE;
        Ok(Self {
            qubits,
            amplitudes,
            parallel: qubits >= PARALLEL_THRESHOLD_QUBITS,
        })
    }

    /// A state from its amplitudes, which must already be normalised. The
    /// caller already holds the vector, so nothing is admitted against a
    /// budget here.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`]; [`QError::InvalidInput`]
    /// for a length other than `2^qubits`, a non-finite amplitude, or a
    /// squared norm further than [`NORM_TOLERANCE`] from one — the vector is
    /// refused, never rescaled.
    pub fn from_amplitudes(qubits: usize, amplitudes: Vec<Complex>) -> Result<Self> {
        let dim = dimension(qubits)?;
        if amplitudes.len() != dim {
            return Err(invalid(
                "statevector.amplitudes",
                format!(
                    "a state on {qubits} qubits has {dim} amplitudes, not {}",
                    amplitudes.len()
                ),
            ));
        }
        if amplitudes
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(invalid(
                "statevector.amplitudes",
                "an amplitude is not finite".into(),
            ));
        }
        let state = Self {
            qubits,
            amplitudes,
            parallel: qubits >= PARALLEL_THRESHOLD_QUBITS,
        };
        let norm = state.norm_squared();
        if (norm - 1.0).abs() > NORM_TOLERANCE {
            return Err(invalid(
                "statevector.amplitudes",
                format!(
                    "the squared norm is {norm}, further than {NORM_TOLERANCE:e} from one; \
                     normalise the vector before handing it over"
                ),
            ));
        }
        Ok(state)
    }

    /// Choose the register size from which gates are applied in parallel.
    #[must_use]
    pub fn with_parallel_threshold(mut self, qubits: usize) -> Self {
        self.parallel = self.qubits >= qubits;
        self
    }

    /// Number of qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The amplitudes, indexed by basis state.
    #[must_use]
    pub fn amplitudes(&self) -> &[Complex] {
        &self.amplitudes
    }

    /// One partial result per grain, in grain order whatever the schedule.
    fn per_grain<T: Send>(&self, f: impl Fn(usize, &[Complex]) -> T + Sync) -> Vec<T> {
        if self.parallel {
            self.amplitudes
                .par_chunks(GRAIN)
                .enumerate()
                .map(|(g, chunk)| f(g * GRAIN, chunk))
                .collect()
        } else {
            self.amplitudes
                .chunks(GRAIN)
                .enumerate()
                .map(|(g, chunk)| f(g * GRAIN, chunk))
                .collect()
        }
    }

    /// `⟨ψ|ψ⟩`.
    #[must_use]
    pub fn norm_squared(&self) -> f64 {
        self.per_grain(|_, chunk| norm_grain(chunk))
            .into_iter()
            .fold(0.0, |acc, x| acc + x)
    }

    fn check_qubit(&self, qubit: usize) -> Result<()> {
        check_qubit(qubit, self.qubits)
    }

    /// `[p₀, p₁]`, unnormalised: the squared weight of each outcome.
    fn outcome_weights(&self, qubit: usize) -> [f64; 2] {
        self.per_grain(|offset, chunk| weights(chunk, offset, qubit))
            .into_iter()
            .fold([0.0, 0.0], |acc, w| [acc[0] + w[0], acc[1] + w[1]])
    }

    /// Probability that measuring `qubit` reads `1`, as a fraction of the
    /// state's squared norm.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn probability_one(&self, qubit: usize) -> Result<f64> {
        self.check_qubit(qubit)?;
        let [p0, p1] = self.outcome_weights(qubit);
        Ok(p1 / (p0 + p1))
    }

    /// `|aᵢ|²` for every basis state.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] when the eight bytes per basis state do not
    /// fit the budget.
    pub fn probabilities(&self, ctx: &Ctx) -> Result<Vec<f64>> {
        admit(ctx, bytes_of(self.amplitudes.len(), size_of::<f64>()))?;
        Ok(self.amplitudes.iter().map(|z| z.norm_sqr()).collect())
    }

    /// Apply one gate.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a wrong operand count, an operand outside
    /// the register, a repeated operand or a non-finite angle.
    pub fn apply_gate(&mut self, gate: Gate, qubits: &[usize]) -> Result<()> {
        validate(gate, qubits, self.qubits)?;
        if let (Gate::Swap, &[a, b]) = (gate, qubits) {
            exchange(&mut self.amplitudes, a, b, self.parallel);
            return Ok(());
        }
        for &(target, controls, kernel) in lower(gate, qubits)?.applications() {
            apply_kernel(
                &mut self.amplitudes,
                target,
                controls,
                &kernel,
                self.parallel,
            );
        }
        Ok(())
    }

    /// Queue one gate on `run`, applying what is queued first when the gate
    /// does not fit beside it.
    fn queue_gate(&mut self, run: &mut Run, gate: Gate, qubits: &[usize]) -> Result<()> {
        validate(gate, qubits, self.qubits)?;
        for &step in lower(gate, qubits)?.applications() {
            if !run.admits(&step) {
                run.flush(&mut self.amplitudes, self.qubits, self.parallel);
            }
            run.push(step);
        }
        Ok(())
    }

    /// Multiply every amplitude by `e^{iφ}`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite phase.
    pub fn apply_global_phase(&mut self, phase: f64) -> Result<()> {
        let Some(factor) = phase_factor(phase)? else {
            return Ok(());
        };
        let scale = |chunk: &mut [Complex]| {
            for z in chunk.iter_mut() {
                *z = factor * *z;
            }
        };
        if self.parallel {
            self.amplitudes.par_chunks_mut(GRAIN).for_each(scale);
        } else {
            scale(&mut self.amplitudes);
        }
        Ok(())
    }

    /// Measure `qubit` in the computational basis, collapsing the state.
    ///
    /// Consumes one draw. The surviving half is rescaled so the squared norm
    /// is what it was before the measurement.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register;
    /// [`QError::Numeric`] if the state has no weight on the outcome drawn,
    /// which a state of zero or non-finite norm produces.
    pub fn measure(&mut self, qubit: usize, rng: &mut SplitMix64) -> Result<bool> {
        self.check_qubit(qubit)?;
        let draw = rng.next_f64();
        let [p0, p1] = self.outcome_weights(qubit);
        let (outcome, kernel) = collapse(p0, p1, draw)?;
        apply_kernel(&mut self.amplitudes, qubit, 0, &kernel, self.parallel);
        Ok(outcome)
    }

    /// Return `qubit` to `|0⟩`: a measurement, then an `X` if it read `1`.
    /// Consumes one draw and returns the outcome that was discarded.
    ///
    /// # Errors
    /// As [`Self::measure`].
    pub fn reset(&mut self, qubit: usize, rng: &mut SplitMix64) -> Result<bool> {
        let outcome = self.measure(qubit, rng)?;
        if outcome {
            apply_kernel(&mut self.amplitudes, qubit, 0, &Kernel::Flip, self.parallel);
        }
        Ok(outcome)
    }

    /// `⟨ψ|P|ψ⟩` as a complex number, before the imaginary rounding residue
    /// is dropped.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the masks were checked to lie inside a register of at most 30 qubits"
    )]
    fn string_bilinear(&self, string: &PauliString) -> Result<Complex> {
        if self.qubits < 64 && (string.x | string.z) >> self.qubits != 0 {
            return Err(invalid(
                "statevector.pauli",
                format!(
                    "the Pauli string acts outside a register of {} qubits",
                    self.qubits
                ),
            ));
        }
        let (x, z) = (string.x as usize, string.z as usize);
        let all = &self.amplitudes;
        let partials = self.per_grain(|offset, chunk| bilinear_grain(chunk, offset, all, 0, x, z));
        let total = partials.into_iter().fold(Complex::ZERO, |acc, p| acc + p);
        Ok(Complex::i_pow(string.y_count()) * total)
    }

    /// `⟨ψ|P|ψ⟩` for one Pauli string: real, because the string is Hermitian.
    ///
    /// The value is the bilinear form of the stored amplitudes and is not
    /// divided by the squared norm.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a string that acts outside the register.
    pub fn expectation(&self, string: &PauliString) -> Result<f64> {
        Ok(self.string_bilinear(string)?.re)
    }

    /// `⟨ψ|H|ψ⟩ = Σ c_k ⟨ψ|P_k|ψ⟩` for a Pauli sum, terms taken in the sum's
    /// canonical order. Complex because the coefficients may be.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the sum is declared on a different number
    /// of qubits or a term acts outside the register; [`QError::Cancelled`].
    pub fn expectation_sum(&self, ctx: &Ctx, sum: &PauliSum) -> Result<Complex> {
        if sum.qubits() != self.qubits {
            return Err(invalid(
                "statevector.pauli_sum",
                format!(
                    "the operator is declared on {} qubits and the state on {}",
                    sum.qubits(),
                    self.qubits
                ),
            ));
        }
        let mut total = Complex::ZERO;
        for (string, coefficient) in sum.terms() {
            ctx.check_cancelled()?;
            total += *coefficient * Complex::real(self.expectation(string)?);
        }
        Ok(total)
    }

    /// `⟨self|other⟩`, conjugating `self`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the registers differ in size.
    pub fn inner(&self, other: &Self) -> Result<Complex> {
        if self.qubits != other.qubits {
            return Err(invalid(
                "statevector.inner",
                format!(
                    "states on {} and {} qubits have no inner product",
                    self.qubits, other.qubits
                ),
            ));
        }
        let partials = self.per_grain(|offset, chunk| {
            chunk
                .iter()
                .zip(&other.amplitudes[offset..offset + chunk.len()])
                .fold(Complex::ZERO, |acc, (a, b)| acc + a.conj() * *b)
        });
        Ok(partials.into_iter().fold(Complex::ZERO, |acc, p| acc + p))
    }

    /// `|⟨self|other⟩|²`, the fidelity of two normalised pure states.
    ///
    /// # Errors
    /// As [`Self::inner`].
    pub fn fidelity(&self, other: &Self) -> Result<f64> {
        Ok(self.inner(other)?.norm_sqr())
    }

    /// Draw `shots` basis states from `|aᵢ|²`, without disturbing the state.
    ///
    /// One draw per shot from a stream seeded with `seed`, inverted through
    /// the cumulative distribution, which is summed serially in index order.
    /// A basis state of zero probability is never returned.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] for the eight bytes per basis state of the
    /// cumulative table or the eight per shot of the result;
    /// [`QError::Numeric`] for a state of zero or non-finite norm;
    /// [`QError::Cancelled`].
    pub fn sample(&self, ctx: &Ctx, shots: usize, seed: u64) -> Result<Vec<usize>> {
        ctx.check_cancelled()?;
        // The running sum of the probabilities, kept at the end of every
        // stretch of `SAMPLE_GRAIN` amplitudes: an eighth of a byte an
        // amplitude where the whole table (until 2026-12-03) was eight, half
        // of what the state itself holds. A shot finds its stretch in the
        // kept sums and walks it, adding from the sum kept before it, which
        // is the addition the whole table made: the same index for every
        // draw, to the bit.
        let stretches = self.amplitudes.len().div_ceil(SAMPLE_GRAIN);
        let table = bytes_of(stretches, size_of::<f64>());
        let _memory = Reservation::new(ctx, table)?;
        admit(ctx, bytes_of(shots, size_of::<usize>()))?;
        let mut ends = Vec::with_capacity(stretches);
        let mut running = 0.0;
        for stretch in self.amplitudes.chunks(SAMPLE_GRAIN) {
            for z in stretch {
                running += z.norm_sqr();
            }
            ends.push(running);
        }
        if !(running > 0.0 && running.is_finite()) {
            return Err(QError::Numeric {
                operation: "statevector::sample".into(),
                message: format!("the squared norm is {running}"),
            });
        }
        let mut rng = SplitMix64::new(seed);
        let last = self.amplitudes.len() - 1;
        let mut out = Vec::with_capacity(shots);
        for shot in 0..shots {
            if shot.is_multiple_of(GRAIN) {
                ctx.check_cancelled()?;
            }
            let r = rng.next_f64() * running;
            // Every sum of a stretch that ends at or below the draw is at or
            // below it; the first stretch that ends above holds the index.
            let stretch = ends.partition_point(|&c| c <= r);
            let mut index = stretch * SAMPLE_GRAIN;
            if stretch < stretches {
                let mut sum = if stretch == 0 { 0.0 } else { ends[stretch - 1] };
                let end = (index + SAMPLE_GRAIN).min(self.amplitudes.len());
                for z in &self.amplitudes[index..end] {
                    sum += z.norm_sqr();
                    if sum > r {
                        break;
                    }
                    index += 1;
                }
            }
            out.push(index.min(last));
        }
        Ok(out)
    }
}

/// Execute `circuit` from `|0…0⟩`.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_QUBITS`]; [`QError::MemoryExceeded`]
/// when the amplitudes do not fit the budget; [`QError::Cancelled`], checked
/// before every instruction; [`QError::Numeric`] from a measurement of a state
/// that has lost its norm.
pub fn run(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    let state = Statevector::zero(ctx, circuit.qubits())?;
    evolve(ctx, state, circuit, options)
}

/// Execute `circuit` on a state the caller prepared.
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] when the state and the circuit
/// are on registers of different sizes.
pub fn evolve(
    ctx: &Ctx,
    state: Statevector,
    circuit: &Circuit,
    options: &Options,
) -> Result<Output> {
    if state.qubits() != circuit.qubits() {
        return Err(invalid(
            "statevector.state",
            format!(
                "the state is on {} qubits and the circuit on {}",
                state.qubits(),
                circuit.qubits()
            ),
        ));
    }
    let mut state = state.with_parallel_threshold(options.parallel_threshold_qubits);
    let mut rng = SplitMix64::new(options.seed.unwrap_or_else(|| ctx.seed()));
    let mut clbits = vec![false; circuit.clbits()];
    let (mut measurements, mut resets) = (0, 0);
    // Gates are queued and applied a run at a time on a register larger than
    // a group; anything that reads the state applies the queue first.
    let grouped = options.local_qubits > MIN_LOW_QUBITS && state.qubits > options.local_qubits;
    let mut queued = Run::new(options.local_qubits);
    for instruction in circuit.instructions() {
        ctx.check_cancelled()?;
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                if condition.is_none_or(|c| clbits[c]) {
                    if grouped {
                        state.queue_gate(&mut queued, *gate, qubits)?;
                    } else {
                        state.apply_gate(*gate, qubits)?;
                    }
                }
            }
            Instruction::Measure { qubit, clbit } => {
                queued.flush(&mut state.amplitudes, state.qubits, state.parallel);
                clbits[*clbit] = state.measure(*qubit, &mut rng)?;
                measurements += 1;
            }
            Instruction::Reset { qubit } => {
                queued.flush(&mut state.amplitudes, state.qubits, state.parallel);
                state.reset(*qubit, &mut rng)?;
                resets += 1;
            }
        }
    }
    queued.flush(&mut state.amplitudes, state.qubits, state.parallel);
    state.apply_global_phase(circuit.global_phase())?;
    Ok(Output {
        state,
        clbits,
        measurements,
        resets,
    })
}
