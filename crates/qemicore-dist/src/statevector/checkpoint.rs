//! Shard checkpoints, kept on the workers, and the resumption of a run from
//! them after a worker is lost.
//!
//! # Where the copies are
//!
//! At a checkpoint every worker copies its shard (a *snapshot*) and trades a
//! copy with its **buddy**, rank `r ⊕ 1`: over their link in peer mode,
//! through the coordinator (fetched from `r`, kept by `r ⊕ 1`) in relay mode.
//! Every shard is then held three times — live, and as a snapshot on two
//! workers — and losing any one worker, or any set of workers that does not
//! include both halves of a buddy pair, loses no snapshot. The coordinator
//! keeps only the [`Checkpoint`] record: the run the snapshots belong to, its
//! layout, which link held which rank, and the position in the circuit with
//! the measurement stream and classical bits (`super::Progress`). No register
//! is ever gathered on the coordinator, so checkpoints do not bound the
//! register by the coordinator's memory.
//!
//! # Resuming
//!
//! The run is re-sharded over the largest power of two of the workers left —
//! never more shards than before — so each new shard is a run of whole old
//! shards: new rank `r'` of `W'` is old ranks `r'·W/W' … (r'+1)·W/W' − 1`,
//! concatenated in rank order, because the top qubits select the shard. The
//! coordinator fetches those snapshots from whichever worker holds each (the
//! rank itself or its buddy), one new shard at a time, and restores it on its
//! new host. The amplitudes are moved, never computed, so the restored
//! register is the checkpointed one bit for bit; the rest of the circuit,
//! with the measurement stream resumed where it stood, is the uninterrupted
//! run's.
//!
//! A checkpoint is taken on the in-process layout (remapping undone) with an
//! empty batch, so the record needs no layout of qubits besides the shard
//! count. Snapshots are keyed by their run and instruction, and a new
//! checkpoint is written **beside** the last complete one: only once every
//! worker has confirmed it does the coordinator replace its record and tell
//! the workers to release the older snapshots. A loss in the middle of a
//! checkpoint therefore resumes from the previous one. The price is memory:
//! three shards per worker at rest (live, own and buddy's snapshot), five
//! while a checkpoint is being taken. Snapshots outlive the run that took
//! them — a resumed run restores from them — until a later checkpoint is
//! released or a fresh run starts.

use crate::coordinator::Session;
use crate::wire::Message;

use super::{Exec, Expect, Host, Layout, Pass, Progress, Traffic};

/// What the coordinator keeps of a checkpoint; the amplitudes are on the
/// workers.
#[derive(Debug, Clone)]
pub(super) struct Checkpoint {
    /// The run the snapshots were taken in.
    run: u64,
    /// The instruction it stands before.
    at: u64,
    /// Its layout.
    layout: Layout,
    /// The link that held each rank (and so its snapshot); rank `r`'s copy is
    /// also on the link of rank `r ⊕ 1`.
    holders: Vec<usize>,
    /// Where the circuit stood.
    pub(super) progress: Progress,
    /// What the run had moved by then.
    pub(super) traffic: Traffic,
}

impl Checkpoint {
    /// Whether every snapshot is still held by a live worker and the workers
    /// left give no more shards than the checkpoint had.
    pub(super) fn recoverable(&self, session: &Session) -> bool {
        let live = |index: usize| session.links.get(index).is_some_and(Option::is_some);
        let shards = super::prev_power_of_two(session.live());
        shards >= 1
            && shards <= self.layout.shards()
            && (0..self.holders.len())
                .all(|rank| live(self.holders[rank]) || live(self.holders[rank ^ 1]))
    }

    /// The live link holding rank `rank`'s snapshot.
    fn source(&self, session: &Session, rank: usize) -> usize {
        let live = |index: usize| session.links.get(index).is_some_and(Option::is_some);
        if live(self.holders[rank]) {
            self.holders[rank]
        } else {
            self.holders[rank ^ 1]
        }
    }
}

impl Exec<'_> {
    /// Take a checkpoint at `progress`: every worker snapshots its shard and
    /// its buddy keeps a copy. Skipped for a pass that takes none (a query),
    /// and for a single shard or one on the coordinator, which have no buddy.
    pub(super) fn checkpoint(&mut self, progress: &Progress) -> Pass<()> {
        let shards = self.layout.shards();
        if self.checkpoint.is_none() || shards < 2 || matches!(self.hosts, [Host::Local(_)]) {
            return Ok(());
        }
        self.unmap()?;
        self.flush()?;
        let (run, at) = (self.run, progress.next as u64);
        if self.linked {
            self.each(Expect::Done, |rank| {
                (
                    Message::ShardCheckpoint {
                        run,
                        at,
                        buddy: Some((rank ^ 1) as u64),
                    },
                    Vec::new(),
                )
            })?;
            self.traffic.amplitudes_peer += 1u64 << self.layout.qubits;
        } else {
            self.each(Expect::Done, |_| {
                (
                    Message::ShardCheckpoint {
                        run,
                        at,
                        buddy: None,
                    },
                    Vec::new(),
                )
            })?;
            for rank in 0..shards {
                let shard = self.fetch(rank, 0)?;
                let keep = Message::ShardKeep {
                    run,
                    at,
                    rank: rank as u64,
                };
                self.call(rank ^ 1, &keep, &shard, Expect::Done)?;
                self.traffic.amplitudes_out += shard.len() as u64 / 2;
            }
        }
        // Complete: the workers may drop every older snapshot. No reply is
        // awaited; a worker that is gone by now is noticed by the next
        // request.
        let holders: Vec<usize> = self
            .hosts
            .iter()
            .filter_map(|host| match host {
                Host::Remote(index) => Some(*index),
                Host::Local(_) => None,
            })
            .collect();
        for &index in &holders {
            let _ = self.post_link(index, &Message::ShardRelease { run, at }, &[]);
        }
        self.traffic.checkpoints += 1;
        let record = Checkpoint {
            run,
            at,
            layout: self.layout,
            holders,
            progress: progress.clone(),
            traffic: self.traffic,
        };
        if let Some(slot) = self.checkpoint.as_mut() {
            **slot = Some(record);
        }
        Ok(())
    }

    /// Rebuild every shard of this pass's layout from the snapshots of `cp`,
    /// one new shard in flight at a time.
    pub(super) fn restore(&mut self, cp: &Checkpoint) -> Pass<()> {
        let (old, new) = (cp.layout, self.layout);
        let ratio = old.shards() / new.shards();
        for rank in 0..new.shards() {
            self.ctx.check_cancelled()?;
            let mut amplitudes = Vec::with_capacity(2 * new.shard_len());
            for piece in rank * ratio..(rank + 1) * ratio {
                let source = cp.source(self.session, piece);
                let fetch = Message::ShardSnapshot {
                    run: cp.run,
                    at: cp.at,
                    rank: piece as u64,
                };
                let frame = self.call_link(source, (&fetch, &[]), Expect::Data, cp.run)?;
                self.traffic.amplitudes_in += frame.payload.len() as u64 / 2;
                amplitudes.extend(frame.payload);
            }
            let restore = Message::ShardRestore {
                run: self.run,
                qubits: new.qubits as u64,
                global: new.global as u64,
                rank: rank as u64,
            };
            self.call(rank, &restore, &amplitudes, Expect::Done)?;
            self.traffic.amplitudes_out += amplitudes.len() as u64 / 2;
        }
        Ok(())
    }
}
