//! One shard of a register, and what a worker does with the messages about it.
//!
//! A [`Holder`] is the same code wherever it lives: in a worker process, or in
//! the coordinator when no worker is left. Every number it changes is changed
//! by `qemicore_sim::statevector::shard`, the in-process simulator's own
//! kernels; this file decides only *which* amplitudes a step touches, from
//! the shard's rank. A swap (remapping) and a checkpoint move amplitudes
//! without changing any.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_sim::statevector::shard::{self, REDUCTION_GRAIN, Shape, Step};
use qemicore_sim::statevector::{MAX_QUBITS, PARALLEL_THRESHOLD_QUBITS};

use super::peer::{self, Links, PeerError};
use crate::wire::{Message, ShardOp, ShardReduction};

/// How a register is cut: `2^global` shards of `2^local` amplitudes, shard
/// `r` holding the indices whose top `global` bits read `r`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) qubits: usize,
    pub(crate) global: usize,
}

impl Layout {
    pub(crate) const fn local(self) -> usize {
        self.qubits - self.global
    }

    pub(crate) const fn shards(self) -> usize {
        1 << self.global
    }

    pub(crate) const fn shard_len(self) -> usize {
        1 << self.local()
    }

    pub(crate) const fn local_mask(self) -> usize {
        self.shard_len() - 1
    }

    /// Whether each shard's grains are whole in-process reduction grains, so
    /// that a holder can compute its own partials: one shard holds the whole
    /// register, or a shard is a multiple of a grain.
    pub(crate) const fn whole_grains(self) -> bool {
        self.global == 0 || self.shard_len() >= REDUCTION_GRAIN
    }
}

/// One step a holder applies without reading another shard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Op {
    /// A kernel application in the whole register's numbering.
    Step(Step),
    /// Every amplitude times this factor.
    Rotate(Complex),
}

impl Op {
    /// The op as it travels, with its kernel values appended to `values`.
    pub(crate) fn encode(&self, values: &mut Vec<f64>) -> ShardOp {
        match self {
            Self::Rotate(f) => {
                values.extend([f.re, f.im]);
                ShardOp::Rotate
            }
            Self::Step(step) => {
                for z in step.values() {
                    values.extend([z.re, z.im]);
                }
                let (target, controls) = (step.target() as u64, step.controls() as u64);
                match step.shape() {
                    Shape::Matrix => ShardOp::Matrix { target, controls },
                    Shape::Diagonal => ShardOp::Diagonal { target, controls },
                    Shape::Phase => ShardOp::Phase { target, controls },
                    Shape::Flip => ShardOp::Flip { target, controls },
                }
            }
        }
    }

    /// The op of `wire`, taking its kernel values from the front of `values`.
    pub(crate) fn decode(wire: ShardOp, values: &mut &[f64]) -> std::result::Result<Self, String> {
        let (shape, target, controls) = match wire {
            ShardOp::Rotate => {
                let factor = take(values, 1)?;
                return Ok(Self::Rotate(factor[0]));
            }
            ShardOp::Matrix { target, controls } => (Shape::Matrix, target, controls),
            ShardOp::Diagonal { target, controls } => (Shape::Diagonal, target, controls),
            ShardOp::Phase { target, controls } => (Shape::Phase, target, controls),
            ShardOp::Flip { target, controls } => (Shape::Flip, target, controls),
        };
        let kernel = take(values, shape.values())?;
        let as_usize = |v: u64| usize::try_from(v).map_err(|e| e.to_string());
        Step::new(shape, as_usize(target)?, as_usize(controls)?, &kernel)
            .map(Self::Step)
            .map_err(|e| e.to_string())
    }
}

/// `count` complex numbers from the front of `values`.
fn take(values: &mut &[f64], count: usize) -> std::result::Result<Vec<Complex>, String> {
    if values.len() < 2 * count {
        return Err("the payload is shorter than its kernels".into());
    }
    let (head, tail) = values.split_at(2 * count);
    *values = tail;
    complex(head)
}

/// `(re, im)` pairs as complex numbers.
pub(crate) fn complex(values: &[f64]) -> std::result::Result<Vec<Complex>, String> {
    if !values.len().is_multiple_of(2) {
        return Err(format!("{} numbers are not complex pairs", values.len()));
    }
    Ok(values
        .chunks_exact(2)
        .map(|p| Complex::new(p[0], p[1]))
        .collect())
}

/// Complex numbers as `(re, im)` pairs.
pub(crate) fn pairs(values: &[Complex]) -> Vec<f64> {
    values.iter().flat_map(|z| [z.re, z.im]).collect()
}

/// One shard of a register.
#[derive(Debug)]
pub(crate) struct Holder {
    pub(crate) run: u64,
    rank: usize,
    layout: Layout,
    amplitudes: Vec<Complex>,
    parallel: bool,
}

impl Holder {
    /// Shard `rank` of `|0…0⟩`: amplitude one at index zero of shard zero.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a rank outside the layout or no local
    /// qubit with more than one shard; [`QError::Unsupported`] for a shard
    /// past the simulator's [`MAX_QUBITS`]; [`QError::MemoryExceeded`].
    pub(crate) fn open(ctx: &Ctx, run: u64, layout: Layout, rank: usize) -> Result<Self> {
        if layout.global > layout.qubits || (layout.global > 0 && layout.local() == 0) {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!(
                    "{} shards of a {}-qubit register leave no local qubit",
                    1u128 << layout.global.min(127),
                    layout.qubits
                ),
            });
        }
        if layout.local() > MAX_QUBITS || layout.global >= usize::BITS as usize - 1 {
            return Err(QError::Unsupported {
                what: format!("a shard of {} qubits", layout.local()),
                hint: Some(format!(
                    "one holder stops at {MAX_QUBITS} qubits; spread the register over more \
                     workers"
                )),
            });
        }
        if rank >= layout.shards() {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!("rank {rank} of {} shards", layout.shards()),
            });
        }
        let len = layout.shard_len();
        let bytes = (len as u64).saturating_mul(size_of::<Complex>() as u64);
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        let mut amplitudes = vec![Complex::ZERO; len];
        if rank == 0 {
            amplitudes[0] = Complex::ONE;
        }
        Ok(Self {
            run,
            rank,
            layout,
            amplitudes,
            parallel: layout.local() >= PARALLEL_THRESHOLD_QUBITS,
        })
    }

    /// Shard `rank` of a register held elsewhere until now: a checkpoint's
    /// amplitudes, bit for bit.
    ///
    /// # Errors
    /// As [`Self::open`], and [`QError::InvalidInput`] for amplitudes that
    /// are not one shard's.
    pub(crate) fn restore(
        ctx: &Ctx,
        run: u64,
        layout: Layout,
        rank: usize,
        amplitudes: Vec<Complex>,
    ) -> Result<Self> {
        let mut holder = Self::open(ctx, run, layout, rank)?;
        if amplitudes.len() != layout.shard_len() {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!(
                    "{} amplitudes restored into a shard of {}",
                    amplitudes.len(),
                    layout.shard_len()
                ),
            });
        }
        holder.amplitudes = amplitudes;
        Ok(holder)
    }

    pub(crate) const fn rank(&self) -> usize {
        self.rank
    }

    pub(crate) fn amplitudes(&self) -> &[Complex] {
        &self.amplitudes
    }

    /// The half a swap of rank bit `global` with local qubit `local` moves
    /// out of this shard: the indices whose `local` bit differs from this
    /// shard's `global` bit, in index order.
    pub(crate) fn swap_half(&self, global: usize, local: usize) -> Result<Vec<Complex>> {
        let bit = self.swap_bit(global, local)?;
        Ok(self
            .amplitudes
            .iter()
            .enumerate()
            .filter(|(j, _)| (j >> local) & 1 == bit)
            .map(|(_, z)| *z)
            .collect())
    }

    /// Replace the half [`Self::swap_half`] moves out by the partner's: a
    /// move, no arithmetic.
    pub(crate) fn swap_in(
        &mut self,
        global: usize,
        local: usize,
        theirs: &[Complex],
    ) -> Result<()> {
        let bit = self.swap_bit(global, local)?;
        if theirs.len() != self.amplitudes.len() / 2 {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!(
                    "the partner sent {} amplitudes for a half shard of {}",
                    theirs.len(),
                    self.amplitudes.len() / 2
                ),
            });
        }
        let slots = self
            .amplitudes
            .iter_mut()
            .enumerate()
            .filter(|(j, _)| (j >> local) & 1 == bit)
            .map(|(_, z)| z);
        for (slot, z) in slots.zip(theirs) {
            *slot = *z;
        }
        Ok(())
    }

    /// The value of the `local` bit on the indices a swap moves: `1` on the
    /// lower partner (its `global` rank bit clear), `0` on the upper.
    fn swap_bit(&self, global: usize, local: usize) -> Result<usize> {
        if global >= self.layout.global || local >= self.layout.local() {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!(
                    "a swap of rank bit {global} with local qubit {local} in a layout of {} \
                     sharded and {} local qubits",
                    self.layout.global,
                    self.layout.local()
                ),
            });
        }
        Ok(1 - ((self.rank >> global) & 1))
    }

    /// Whether this shard's index has every bit of the step's global
    /// controls set, so the step acts on it at all.
    fn selected(&self, step: &Step) -> bool {
        let global = step.controls() >> self.layout.local();
        self.rank & global == global
    }

    /// Which half of the pair this shard holds for a sharded target.
    pub(crate) fn upper(&self, step: &Step) -> bool {
        (self.rank >> (step.target() - self.layout.local())) & 1 == 1
    }

    fn check(&self, step: &Step) -> Result<()> {
        if step.target() >= self.layout.qubits || step.controls() >> self.layout.qubits != 0 {
            return Err(QError::InvalidInput {
                field: "dist.shard".into(),
                message: format!(
                    "a step on qubit {} under controls {:#b} is outside a register of {}",
                    step.target(),
                    step.controls(),
                    self.layout.qubits
                ),
            });
        }
        Ok(())
    }

    /// Apply one op that reads no other shard.
    pub(crate) fn apply(&mut self, op: &Op) -> Result<()> {
        let step = match op {
            Op::Rotate(factor) => {
                shard::rotate(&mut self.amplitudes, *factor);
                return Ok(());
            }
            Op::Step(step) => step,
        };
        self.check(step)?;
        if !self.selected(step) {
            return Ok(());
        }
        let local = self.layout.local();
        let controls = step.controls() & self.layout.local_mask();
        if step.target() < local {
            let here = step.with_operands(step.target(), controls);
            return shard::apply(&mut self.amplitudes, &here, self.parallel);
        }
        if step.mixes() {
            return Err(QError::Internal {
                location: "qemicore_dist::statevector::holder".into(),
                message: "a step that reads another shard was sent without it".into(),
            });
        }
        let upper = self.upper(step);
        shard::apply_half(
            &mut self.amplitudes,
            &[],
            &step.with_operands(0, controls),
            upper,
        )
    }

    /// The amplitudes on the local indices with every `controls` bit set.
    pub(crate) fn active(&self, controls: usize) -> Vec<Complex> {
        shard::active(&self.amplitudes, controls)
    }

    /// This shard's side of a step on a sharded qubit, given the partner's
    /// active amplitudes.
    pub(crate) fn pair(&mut self, step: &Step, theirs: &[Complex], upper: bool) -> Result<()> {
        self.check(step)?;
        let local = self.layout.local();
        if step.target() < local || !self.selected(step) || self.upper(step) != upper {
            return Err(QError::Internal {
                location: "qemicore_dist::statevector::holder".into(),
                message: format!(
                    "shard {} was asked for the {} side of a step on qubit {} under controls \
                     {:#b}",
                    self.rank,
                    if upper { "upper" } else { "lower" },
                    step.target(),
                    step.controls()
                ),
            });
        }
        let controls = step.controls() & self.layout.local_mask();
        shard::apply_half(
            &mut self.amplitudes,
            theirs,
            &step.with_operands(0, controls),
            upper,
        )
    }

    /// The reduction's partial per in-process grain of this shard, in grain
    /// order, as `f64` values. `partner` is the shard (and its rank) a
    /// bilinear form reads when its `x` mask reaches a sharded qubit.
    pub(crate) fn partials(
        &self,
        reduction: ShardReduction,
        partner: Option<(usize, &[Complex])>,
    ) -> Result<Vec<f64>> {
        if !self.layout.whole_grains() {
            return Err(QError::Internal {
                location: "qemicore_dist::statevector::holder".into(),
                message: "partials asked of a shard smaller than a reduction grain".into(),
            });
        }
        let len = self.layout.shard_len();
        let offset = self.rank * len;
        let grains = self.amplitudes.chunks(REDUCTION_GRAIN).enumerate();
        let start = |g: usize| offset + g * REDUCTION_GRAIN;
        Ok(match reduction {
            ShardReduction::Norm => self
                .amplitudes
                .chunks(REDUCTION_GRAIN)
                .map(shard::norm_grain)
                .collect(),
            ShardReduction::Weights { qubit } => {
                let qubit = as_usize(qubit)?;
                if qubit >= self.layout.qubits {
                    return Err(QError::InvalidInput {
                        field: "dist.shard".into(),
                        message: format!("qubit {qubit} is outside the register"),
                    });
                }
                grains
                    .flat_map(|(g, chunk)| shard::weights_grain(chunk, start(g), qubit))
                    .collect()
            }
            ShardReduction::Bilinear { x, z } => {
                let (x, z) = (as_usize(x)?, as_usize(z)?);
                if (x | z) >> self.layout.qubits != 0 {
                    return Err(QError::InvalidInput {
                        field: "dist.shard".into(),
                        message: "the Pauli masks act outside the register".into(),
                    });
                }
                let wanted = self.rank ^ (x >> self.layout.local());
                let (other, other_offset) = match partner {
                    Some((rank, amplitudes)) if rank == wanted && amplitudes.len() == len => {
                        (amplitudes, rank * len)
                    }
                    None if wanted == self.rank => (self.amplitudes.as_slice(), offset),
                    _ => {
                        return Err(QError::InvalidInput {
                            field: "dist.shard".into(),
                            message: format!(
                                "the bilinear form on shard {} reads shard {wanted}, which was \
                                 not sent",
                                self.rank
                            ),
                        });
                    }
                };
                grains
                    .flat_map(|(g, chunk)| {
                        let p = shard::bilinear_grain(chunk, start(g), other, other_offset, x, z);
                        [p.re, p.im]
                    })
                    .collect()
            }
        })
    }
}

fn as_usize(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|e| QError::InvalidInput {
        field: "dist.shard".into(),
        message: e.to_string(),
    })
}

pub(crate) type Reply = std::result::Result<(Message, Vec<f64>), String>;

/// Whether a message is one of the sharded-statevector requests that count
/// as work for an injected fault.
pub(crate) const fn is_work(message: &Message) -> bool {
    matches!(
        message,
        Message::ShardSteps { .. }
            | Message::ShardFetch { .. }
            | Message::ShardPair { .. }
            | Message::ShardReduce { .. }
            | Message::ShardPeerPair { .. }
            | Message::ShardSwap { .. }
            | Message::ShardPeerSwap { .. }
            | Message::ShardPeerReduce { .. }
            | Message::ShardCheckpoint { .. }
            | Message::ShardKeep { .. }
            | Message::ShardSnapshot { .. }
            | Message::ShardRestore { .. }
    )
}

/// A copy of one shard at a checkpoint.
#[derive(Debug)]
struct Snapshot {
    /// The checkpoint: its run and the instruction it stands before.
    key: (u64, u64),
    rank: usize,
    amplitudes: Vec<Complex>,
}

/// Everything a worker holds of sharded runs: the live shard, the snapshots
/// of the last checkpoint (its own and its buddy's), and the run's links to
/// the other workers.
#[derive(Debug, Default)]
pub(crate) struct Station {
    /// The interface the coordinator reached this worker on; links listen
    /// there. `None` on the coordinator's own station.
    ip: Option<std::net::IpAddr>,
    holder: Option<Holder>,
    snapshots: Vec<Snapshot>,
    listener: Option<(u64, std::net::TcpListener)>,
    links: Option<Links>,
}

impl Station {
    pub(crate) fn new(ip: Option<std::net::IpAddr>) -> Self {
        Self {
            ip,
            ..Self::default()
        }
    }

    /// A station already holding `holder`: the coordinator's own shard.
    pub(crate) fn holding(holder: Holder) -> Self {
        Self {
            holder: Some(holder),
            ..Self::default()
        }
    }

    /// The answer to one sharded-statevector request; `None` for a message
    /// that takes no reply.
    // One dispatch over every shard request of the protocol.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn serve(&mut self, ctx: &Ctx, message: Message, payload: &[f64]) -> Option<Reply> {
        Some(match message {
            Message::ShardOpen {
                run,
                qubits,
                global,
                rank,
            } => {
                // A fresh run: the last run's checkpoint and links are over.
                self.snapshots.clear();
                self.unlink();
                open(ctx, &mut self.holder, run, [qubits, global, rank])
            }
            Message::ShardSteps { run, ops } => {
                current(&mut self.holder, run).and_then(|h| steps(h, &ops, payload))
            }
            Message::ShardFetch { run, controls } => current(&mut self.holder, run).and_then(|h| {
                let controls = usize::try_from(controls).map_err(|e| e.to_string())?;
                Ok((Message::ShardData { run }, pairs(&h.active(controls))))
            }),
            Message::ShardPair {
                run,
                op,
                upper,
                give_back,
            } => {
                current(&mut self.holder, run).and_then(|h| pair(h, op, upper, give_back, payload))
            }
            Message::ShardReduce {
                run,
                reduction,
                partner,
            } => {
                current(&mut self.holder, run).and_then(|h| reduce(h, reduction, partner, payload))
            }
            Message::ShardClose { run } => {
                if self.holder.as_ref().is_some_and(|h| h.run == run) {
                    self.holder = None;
                    self.unlink();
                }
                return None;
            }
            Message::ShardSwap {
                run,
                global,
                local,
                give_back,
            } => current(&mut self.holder, run).and_then(|h| {
                let (global, local) = (to_usize(global)?, to_usize(local)?);
                let before = if give_back {
                    Some(pairs(
                        &h.swap_half(global, local).map_err(|e| e.to_string())?,
                    ))
                } else {
                    None
                };
                h.swap_in(global, local, &complex(payload)?)
                    .map_err(|e| e.to_string())?;
                Ok(match before {
                    Some(before) => (Message::ShardData { run }, before),
                    None => (Message::ShardDone { run }, Vec::new()),
                })
            }),
            Message::ShardKeep { run, at, rank } => (|| {
                let amplitudes = complex(payload)?;
                self.keep(ctx, (run, at), to_usize(rank)?, amplitudes)?;
                Ok((Message::ShardDone { run }, Vec::new()))
            })(),
            Message::ShardSnapshot { run, at, rank } => (|| {
                let rank = to_usize(rank)?;
                let snapshot = self
                    .snapshots
                    .iter()
                    .find(|s| s.key == (run, at) && s.rank == rank)
                    .ok_or_else(|| {
                        format!("no snapshot of rank {rank} at instruction {at} of run {run}")
                    })?;
                Ok((Message::ShardData { run }, pairs(&snapshot.amplitudes)))
            })(),
            Message::ShardRelease { run, at } => {
                self.snapshots.retain(|s| s.key == (run, at));
                return None;
            }
            Message::ShardRestore {
                run,
                qubits,
                global,
                rank,
            } => (|| {
                self.holder = None;
                self.unlink();
                let layout = Layout {
                    qubits: to_usize(qubits)?,
                    global: to_usize(global)?,
                };
                let holder = Holder::restore(ctx, run, layout, to_usize(rank)?, complex(payload)?)
                    .map_err(|e| e.to_string())?;
                self.holder = Some(holder);
                Ok((Message::ShardDone { run }, Vec::new()))
            })(),
            Message::ShardPeerListen { run } => self.listen(run),
            Message::ShardPeerTable {
                run,
                token,
                addresses,
                silence_ms,
            } => self.link(ctx, run, &token, &addresses, silence_ms),
            Message::ShardPeerPair { run, op, partner } => {
                self.over_link(run, partner, |holder, links| {
                    peer_pair(ctx, holder, links, op, partner, payload)
                })
            }
            Message::ShardPeerSwap {
                run,
                global,
                local,
                partner,
            } => self.over_link(run, partner, |holder, links| {
                let (global, local) = (
                    to_usize(global).map_err(PeerError::Other)?,
                    to_usize(local).map_err(PeerError::Other)?,
                );
                let mine = holder
                    .swap_half(global, local)
                    .map_err(|e| PeerError::Other(e.to_string()))?;
                let theirs =
                    links.trade(ctx, to_usize(partner).map_err(PeerError::Other)?, &mine)?;
                holder
                    .swap_in(global, local, &theirs)
                    .map_err(|e| PeerError::Other(e.to_string()))?;
                Ok((Message::ShardDone { run }, Vec::new()))
            }),
            Message::ShardPeerReduce {
                run,
                reduction,
                partner,
            } => self.over_link(run, partner, |holder, links| {
                let rank = to_usize(partner).map_err(PeerError::Other)?;
                let theirs = links.trade(ctx, rank, holder.amplitudes())?;
                let partials = holder
                    .partials(reduction, Some((rank, &theirs)))
                    .map_err(|e| PeerError::Other(e.to_string()))?;
                Ok((Message::ShardPartials { run }, partials))
            }),
            Message::ShardCheckpoint { run, at, buddy } => self.checkpoint(ctx, (run, at), buddy),
            _ => return None,
        })
    }

    /// Keep a snapshot, replacing one of the same checkpoint and rank.
    fn keep(
        &mut self,
        ctx: &Ctx,
        key: (u64, u64),
        rank: usize,
        amplitudes: Vec<Complex>,
    ) -> std::result::Result<(), String> {
        let bytes = (amplitudes.len() as u64).saturating_mul(size_of::<Complex>() as u64);
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes).map_err(|e| e.to_string())?;
        }
        self.snapshots.retain(|s| s.key != key || s.rank != rank);
        self.snapshots.push(Snapshot {
            key,
            rank,
            amplitudes,
        });
        Ok(())
    }

    /// Snapshot the shard as checkpoint `key`, beside the snapshots held
    /// (the last complete checkpoint stays until it is released), and trade
    /// copies with `buddy` over their link.
    fn checkpoint(&mut self, ctx: &Ctx, key: (u64, u64), buddy: Option<u64>) -> Reply {
        let run = key.0;
        let holder = current(&mut self.holder, run)?;
        let (rank, own) = (holder.rank(), holder.amplitudes().to_vec());
        let theirs = match buddy {
            None => None,
            Some(buddy) => {
                let Some(links) = self.links.as_mut().filter(|l| l.run == run) else {
                    return Err(format!("run {run} has no links on this worker"));
                };
                let buddy = to_usize(buddy)?;
                match links.trade(ctx, buddy, &own) {
                    Ok(theirs) => Some((buddy, theirs)),
                    Err(e) => return Ok(e.reply(run)),
                }
            }
        };
        self.keep(ctx, key, rank, own)?;
        if let Some((buddy, theirs)) = theirs {
            self.keep(ctx, key, buddy, theirs)?;
        }
        Ok((Message::ShardDone { run }, Vec::new()))
    }

    fn unlink(&mut self) {
        self.listener = None;
        self.links = None;
    }

    /// Open the run's link listener on the coordinator's interface.
    fn listen(&mut self, run: u64) -> Reply {
        current(&mut self.holder, run)?;
        let ip = self
            .ip
            .ok_or("the coordinator's own shard takes no links")?;
        let listener = peer::listen(ip).map_err(|e| format!("opening a link listener: {e}"))?;
        let address = listener
            .local_addr()
            .map_err(|e| e.to_string())?
            .to_string();
        self.links = None;
        self.listener = Some((run, listener));
        Ok((Message::ShardPeerAddress { run, address }, Vec::new()))
    }

    /// Link with every other rank of the run, then close the listener.
    fn link(
        &mut self,
        ctx: &Ctx,
        run: u64,
        token: &str,
        addresses: &[String],
        silence_ms: u64,
    ) -> Reply {
        let rank = current(&mut self.holder, run)?.rank();
        let token = crate::token::SessionToken::from_hex(token).map_err(|e| e.to_string())?;
        let addresses = addresses
            .iter()
            .map(|a| a.parse().map_err(|e| format!("link address {a:?}: {e}")))
            .collect::<std::result::Result<Vec<std::net::SocketAddr>, String>>()?;
        let (listen_run, listener) = self
            .listener
            .take()
            .ok_or_else(|| format!("run {run} opened no link listener"))?;
        if listen_run != run {
            return Err(format!(
                "the link listener is run {listen_run}'s, not run {run}'s"
            ));
        }
        let plan = peer::Plan {
            run,
            rank,
            token: &token,
            addresses: &addresses,
            silence: std::time::Duration::from_millis(silence_ms.max(1)),
        };
        match peer::link(ctx, &listener, &plan) {
            Ok(links) => {
                self.links = Some(links);
                Ok((Message::ShardDone { run }, Vec::new()))
            }
            Err(e) => Ok(e.reply(run)),
        }
    }

    /// Run `f` on the shard and the links of `run`; a failed link answers as
    /// the loss of its partner.
    fn over_link(
        &mut self,
        run: u64,
        partner: u64,
        f: impl FnOnce(&mut Holder, &mut Links) -> std::result::Result<(Message, Vec<f64>), PeerError>,
    ) -> Reply {
        let holder = current(&mut self.holder, run)?;
        let links = self
            .links
            .as_mut()
            .filter(|l| l.run == run)
            .ok_or_else(|| format!("run {run} has no links on this worker (partner {partner})"))?;
        match f(holder, links) {
            Ok(reply) => Ok(reply),
            Err(e) => Ok(e.reply(run)),
        }
    }
}

/// This worker's side of a mixing step, amplitudes traded with the partner.
fn peer_pair(
    ctx: &Ctx,
    holder: &mut Holder,
    links: &mut Links,
    op: ShardOp,
    partner: u64,
    payload: &[f64],
) -> std::result::Result<(Message, Vec<f64>), PeerError> {
    let mut values = payload;
    let Op::Step(step) = Op::decode(op, &mut values).map_err(PeerError::Other)? else {
        return Err(PeerError::Other("a rotation reads no other shard".into()));
    };
    if !values.is_empty() {
        return Err(PeerError::Other(
            "the payload is longer than its kernel".into(),
        ));
    }
    let controls = step.controls() & holder.layout.local_mask();
    let mine = holder.active(controls);
    let partner = to_usize(partner).map_err(PeerError::Other)?;
    let theirs = links.trade(ctx, partner, &mine)?;
    let upper = holder.upper(&step);
    holder
        .pair(&step, &theirs, upper)
        .map_err(|e| PeerError::Other(e.to_string()))?;
    Ok((Message::ShardDone { run: holder.run }, Vec::new()))
}

fn current(holder: &mut Option<Holder>, run: u64) -> std::result::Result<&mut Holder, String> {
    holder
        .as_mut()
        .filter(|h| h.run == run)
        .ok_or_else(|| format!("run {run} has no shard on this worker"))
}

fn to_usize(v: u64) -> std::result::Result<usize, String> {
    usize::try_from(v).map_err(|e| e.to_string())
}

fn open(
    ctx: &Ctx,
    holder: &mut Option<Holder>,
    run: u64,
    [qubits, global, rank]: [u64; 3],
) -> Reply {
    // The previous run's shard goes first, so that its memory is free for
    // this one.
    *holder = None;
    let layout = Layout {
        qubits: to_usize(qubits)?,
        global: to_usize(global)?,
    };
    *holder = Some(Holder::open(ctx, run, layout, to_usize(rank)?).map_err(|e| e.to_string())?);
    Ok((Message::ShardDone { run }, Vec::new()))
}

fn steps(h: &mut Holder, ops: &[ShardOp], payload: &[f64]) -> Reply {
    let mut values = payload;
    for &wire in ops {
        let op = Op::decode(wire, &mut values)?;
        h.apply(&op).map_err(|e| e.to_string())?;
    }
    if !values.is_empty() {
        return Err("the payload is longer than its kernels".into());
    }
    Ok((Message::ShardDone { run: h.run }, Vec::new()))
}

fn pair(h: &mut Holder, op: ShardOp, upper: bool, give_back: bool, payload: &[f64]) -> Reply {
    let mut values = payload;
    let Op::Step(step) = Op::decode(op, &mut values)? else {
        return Err("a rotation reads no other shard".into());
    };
    let theirs = complex(values)?;
    let controls = step.controls() & h.layout.local_mask();
    let before = give_back.then(|| pairs(&h.active(controls)));
    h.pair(&step, &theirs, upper).map_err(|e| e.to_string())?;
    let run = h.run;
    Ok(match before {
        Some(before) => (Message::ShardData { run }, before),
        None => (Message::ShardDone { run }, Vec::new()),
    })
}

fn reduce(h: &Holder, reduction: ShardReduction, partner: Option<u64>, payload: &[f64]) -> Reply {
    let other = complex(payload)?;
    let partner = match partner {
        Some(rank) => Some((to_usize(rank)?, other.as_slice())),
        None => None,
    };
    let partials = h.partials(reduction, partner).map_err(|e| e.to_string())?;
    Ok((Message::ShardPartials { run: h.run }, partials))
}
