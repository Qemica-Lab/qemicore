//! Distribution of one calculation across worker processes.
//!
//! The fleet case — many jobs, one per process — needs nothing from this
//! crate. This is the other case: **one** calculation too large for one
//! node, spread over several, with the node count joining the thread count
//! as something that changes timing and never results.
//!
//! # The pieces
//!
//! ```text
//! token        SessionToken: a guard against cross-talk, not authentication
//! wire         framed messages over TCP; numbers as f64 bit patterns
//! worker       serve(): a process that computes the tiles it is sent
//! coordinator  Session: connections, heartbeats, the tile queue, the fold
//! fock         DistributedJk (a TwoElectron provider), run_rhf(), run_uhf()
//! df           DistributedDf: the density-fitted build, tiled by auxiliary function
//! statevector  DistributedStatevector: one register sharded over workers,
//!              exchanged relayed or over worker-to-worker links, with
//!              qubit remapping and checkpoints on the workers
//! ```
//!
//! The first calculation distributed is the integral-direct Coulomb and
//! exchange build of Hartree–Fock, cut along the task list the in-process
//! build already has (`qemicore_ints::direct::tasks`). The workers are
//! plain processes speaking a small protocol over `std::net` — no MPI and no
//! new dependency, by a decision of 2026-10-18 — started with the
//! `qemicore-dist-worker` binary of this crate (or, once wired, a `qemicore
//! worker` subcommand).
//!
//! # The determinism argument
//!
//! 1. The tiles are a pure function of the basis and the recorded tile
//!    length; no runtime resource enters their definition.
//! 2. A tile's partial `J`/`K` is a pure function of the problem, the
//!    densities (sent as bit patterns) and the tile; every worker checks it
//!    prepared the coordinator's handle, by a fingerprint of its Schwarz
//!    bounds and task order.
//! 3. Partials are folded into the result in tile order, from slots keyed by
//!    tile index — never in arrival order, never atomically.
//!
//! Hence the same bits from zero, one, two or three workers, with or without
//! a worker lost mid-build; at one task per tile, the bits of the in-process
//! build itself. The integration tests assert each of these with real
//! processes.
//!
//! The second calculation distributed is a statevector simulation
//! ([`statevector`]): the `2^n` amplitudes of one register cut by their top
//! qubits over a power of two of workers, so that no process holds the whole
//! register. Its argument is the same — the in-process kernels per
//! amplitude, the in-process reduction grains folded in grain order — and its
//! result is the in-process simulator's to the bit at every worker count.
//!
//! The density-fitted build ([`df`]) is cut the same way along the auxiliary
//! index, the RI-J/RI-K contractions being running sums over it; at one
//! auxiliary function per tile it is the in-process fitted build to the bit.
//!
//! # What is not here
//!
//! A split density fit (every worker holds the whole fitted tensor), DFT
//! grids or correlated methods; ROHF entry points; remapping across
//! measurements and checkpoints of a one-shard run (see [`statevector`]);
//! scheduler adapters (SLURM/PBS) that would start workers; encryption and
//! authentication; recovery from losing the coordinator.

pub mod coordinator;
pub mod df;
pub mod fock;
pub mod statevector;
pub mod token;
pub mod wire;
pub mod worker;

pub use coordinator::{Cluster, Ledger, Lost, Session, Timeouts};
pub use df::DistributedDf;
pub use fock::{DistributedJk, Tiling, run_rhf, run_uhf};
pub use statevector::{DistributedStatevector, Exchange, ShardOptions};
pub use token::SessionToken;
pub use worker::{Fault, WorkerOptions, serve};
