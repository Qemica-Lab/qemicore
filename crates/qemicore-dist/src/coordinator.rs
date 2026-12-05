//! The coordinator: connections to the workers, and the execution of one
//! split build over them.
//!
//! # A build
//!
//! The task list of the direct build is cut into **tiles** of a fixed number
//! of consecutive tasks ([`crate::fock::Tiling`]); tile `t` is a pure
//! function of the basis, the densities and `t`. The coordinator sends every
//! live worker the densities, then hands out runs of tiles from one queue
//! as workers come free. Partial results land in slots keyed by tile index
//! and are folded into the result **in tile order**, the moment the next tile
//! in order is present — never in arrival order. Which worker computed a
//! tile, and when, is invisible in the sum.
//!
//! # Losing a worker
//!
//! A worker that closes its connection, sends something malformed, reports
//! a failure, or is silent — no tile and no heartbeat — for longer than
//! [`Timeouts::silence`] is dropped from the session, and the tiles it held
//! go back to the front of the queue for the others. When no worker is left,
//! the coordinator computes the remaining tiles itself, with the same
//! function a worker calls. The result is the same bits either way.
//!
//! # Cancellation
//!
//! The coordinator checks `Ctx` while it waits. A cancelled build returns
//! [`QError::Cancelled`] and drops the connection of every worker that had
//! work in flight — their answers would arrive out of step — so a session
//! that saw a cancellation has fewer workers afterwards, or none.

use std::collections::{BTreeMap, VecDeque};
use std::net::{SocketAddr, TcpStream};
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::direct::tasks::{Partial, Parts};

use crate::token::SessionToken;
use crate::wire::{
    Frame, Message, PROTOCOL_VERSION, SLICE, Watch, WireError, read_frame, write_frame,
};

/// How long the coordinator waits, and how often workers report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// TCP connect and handshake, per worker. A worker that refuses the
    /// connection — started, and not yet listening — is tried again until
    /// this long has passed.
    pub connect: Duration,
    /// Interval at which a computing worker sends heartbeats.
    pub heartbeat: Duration,
    /// Silence after which a worker is declared lost. Several heartbeats long.
    pub silence: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            heartbeat: Duration::from_millis(500),
            silence: Duration::from_secs(10),
        }
    }
}

/// The workers of one calculation.
#[derive(Debug, Clone)]
pub struct Cluster {
    /// Worker addresses. Empty is allowed: the coordinator computes alone.
    pub workers: Vec<SocketAddr>,
    /// The token every worker was started with.
    pub token: SessionToken,
    /// Waiting limits.
    pub timeouts: Timeouts,
}

/// A worker dropped from a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lost {
    /// Its address.
    pub address: SocketAddr,
    /// The build it was lost in (`0` before the first).
    pub build: u64,
    /// What happened.
    pub reason: String,
}

/// Who computed what, over the life of a session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ledger {
    /// Builds executed.
    pub builds: u64,
    /// Tiles each worker returned, by address, in connection order.
    pub tiles_remote: Vec<(SocketAddr, u64)>,
    /// Tiles the coordinator computed itself.
    pub tiles_local: u64,
    /// Workers dropped, in the order they were.
    pub lost: Vec<Lost>,
}

/// One worker's connection; its index in `Session::links` is its index in
/// `Ledger::tiles_remote`.
pub(crate) struct Link {
    pub(crate) stream: TcpStream,
    pub(crate) address: SocketAddr,
}

/// Connected, handshaken workers.
pub struct Session {
    pub(crate) links: Vec<Option<Link>>,
    pub(crate) timeouts: Timeouts,
    pub(crate) ledger: Ledger,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("live", &self.live())
            .field("ledger", &self.ledger)
            .finish_non_exhaustive()
    }
}

impl Session {
    /// Connect to every worker of `cluster` and complete the handshake.
    ///
    /// Every worker must answer: one that cannot be reached or refuses is a
    /// configuration error, reported by name, not something to route around
    /// before the calculation has started.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the worker for a refused token or
    /// protocol version, or a peer that does not speak the protocol;
    /// [`QError::Io`] for one that cannot be reached; cancellation.
    pub fn connect(ctx: &Ctx, cluster: &Cluster) -> Result<Self> {
        let mut links = Vec::with_capacity(cluster.workers.len());
        let mut ledger = Ledger::default();
        for (index, &address) in cluster.workers.iter().enumerate() {
            ctx.check_cancelled()?;
            let stream = handshake(ctx, address, &cluster.token, cluster.timeouts)
                .map_err(|e| e.at(index, address))?;
            ledger.tiles_remote.push((address, 0));
            links.push(Some(Link { stream, address }));
        }
        Ok(Self {
            links,
            timeouts: cluster.timeouts,
            ledger,
        })
    }

    /// Workers still in the session.
    #[must_use]
    pub fn live(&self) -> usize {
        self.links.iter().flatten().count()
    }

    /// Who computed what so far.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// Tell every worker the session is over. Best effort.
    pub fn close(&mut self) {
        for link in self.links.iter_mut().flatten() {
            let _ = write_frame(&mut link.stream, &Message::Bye, &[]);
        }
        self.links.clear();
    }

    pub(crate) fn drop_link(&mut self, index: usize, build: u64, reason: String) {
        if let Some(link) = self.links[index].take() {
            self.ledger.lost.push(Lost {
                address: link.address,
                build,
                reason,
            });
        }
    }

    /// Send a problem to every worker and check each prepared the same
    /// handle as the coordinator's. A worker that drops out here is lost; one
    /// that prepared a different handle is refused.
    pub(crate) fn prepare(
        &mut self,
        ctx: &Ctx,
        problem: u64,
        message: &Message,
        payload: &[f64],
        handle: &Handle<'_>,
    ) -> Result<()> {
        let mut sent = Vec::new();
        for index in 0..self.links.len() {
            let Some(link) = self.links[index].as_mut() else {
                continue;
            };
            match write_frame(&mut link.stream, message, payload) {
                Ok(()) => sent.push(index),
                Err(e) => self.drop_link(index, 0, format!("sending the problem: {e}")),
            }
        }
        let cancelled = || ctx.cancel_token().is_cancelled();
        let watch = Watch {
            silence: Some(self.timeouts.silence),
            stop: &cancelled,
        };
        for index in sent {
            let Some(link) = self.links[index].as_mut() else {
                continue;
            };
            let address = link.address;
            match await_reply(&mut link.stream, &watch) {
                Ok(Frame {
                    message:
                        Message::Ready {
                            problem: p,
                            tasks,
                            fingerprint,
                        },
                    ..
                }) if p == problem => {
                    if tasks != handle.tasks as u64 || fingerprint != handle.fingerprint {
                        return Err(QError::InvalidInput {
                            field: format!("dist.workers[{index}]"),
                            message: format!(
                                "worker {address} prepared a different {} ({tasks} tasks, \
                                 fingerprint {fingerprint:016x}; the coordinator has {} tasks, \
                                 {:016x}). It runs a different build of the integral code, and \
                                 its tiles would not be the coordinator's bits",
                                handle.what, handle.tasks, handle.fingerprint
                            ),
                        });
                    }
                }
                Err(WireError::Stopped) => return Err(cancelled_error(ctx)),
                Ok(other) => self.drop_link(index, 0, unexpected(&other.message)),
                Err(e) => self.drop_link(index, 0, format!("preparing the problem: {e}")),
            }
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
    }
}

/// A connection or handshake failure, before it is placed.
enum Handshake {
    Refused(crate::wire::Refusal),
    Unreachable(String),
    Foreign(String),
    Cancelled,
}

impl Handshake {
    fn at(self, index: usize, address: SocketAddr) -> QError {
        let field = format!("dist.workers[{index}]");
        match self {
            Self::Refused(reason) => QError::InvalidInput {
                field,
                message: format!("worker {address} refused the session: {reason}"),
            },
            Self::Foreign(message) => QError::InvalidInput {
                field,
                message: format!("worker {address} did not complete the handshake: {message}"),
            },
            Self::Unreachable(message) => QError::Io {
                path: format!("worker {address}"),
                message,
            },
            Self::Cancelled => QError::Cancelled {
                stage: "dist/connect".into(),
            },
        }
    }
}

/// The pause between attempts on a worker that refuses the connection.
const RETRY: Duration = Duration::from_millis(100);

/// A connection to `address`, waiting out a worker that is not listening yet.
///
/// A batch script starts its workers and its run together, and how long a
/// worker takes to bind its port is the scheduler's to decide. A refused
/// connection is therefore tried again until `timeouts.connect` has passed;
/// any other failure (no route, a timeout) is final at once.
fn open(
    ctx: &Ctx,
    address: SocketAddr,
    timeouts: Timeouts,
) -> std::result::Result<TcpStream, Handshake> {
    let started = Instant::now();
    loop {
        if ctx.cancel_token().is_cancelled() {
            return Err(Handshake::Cancelled);
        }
        // `connect_timeout` refuses a zero duration.
        let left = timeouts
            .connect
            .saturating_sub(started.elapsed())
            .max(Duration::from_millis(1));
        match TcpStream::connect_timeout(&address, left) {
            Ok(stream) => return Ok(stream),
            Err(e)
                if e.kind() == std::io::ErrorKind::ConnectionRefused
                    && started.elapsed() + RETRY < timeouts.connect =>
            {
                std::thread::sleep(RETRY);
            }
            Err(e) => return Err(Handshake::Unreachable(e.to_string())),
        }
    }
}

fn handshake(
    ctx: &Ctx,
    address: SocketAddr,
    token: &SessionToken,
    timeouts: Timeouts,
) -> std::result::Result<TcpStream, Handshake> {
    let unreachable = |e: std::io::Error| Handshake::Unreachable(e.to_string());
    let mut stream = open(ctx, address, timeouts)?;
    stream.set_nodelay(true).map_err(unreachable)?;
    stream.set_read_timeout(Some(SLICE)).map_err(unreachable)?;
    stream
        .set_write_timeout(Some(timeouts.silence.max(timeouts.connect)))
        .map_err(unreachable)?;
    let hello = Message::Hello {
        protocol: PROTOCOL_VERSION,
        token: token.to_hex(),
        heartbeat_ms: u64::try_from(timeouts.heartbeat.as_millis()).unwrap_or(u64::MAX),
        version: env!("CARGO_PKG_VERSION").into(),
    };
    write_frame(&mut stream, &hello, &[]).map_err(|e| Handshake::Unreachable(e.to_string()))?;
    let cancelled = || ctx.cancel_token().is_cancelled();
    let watch = Watch {
        silence: Some(timeouts.connect),
        stop: &cancelled,
    };
    match read_frame(&mut stream, &watch) {
        Ok(Frame {
            message: Message::Welcome { protocol, .. },
            ..
        }) => {
            if protocol == PROTOCOL_VERSION {
                Ok(stream)
            } else {
                Err(Handshake::Refused(crate::wire::Refusal::ProtocolVersion {
                    worker: protocol,
                    coordinator: PROTOCOL_VERSION,
                }))
            }
        }
        Ok(Frame {
            message: Message::Refused { reason },
            ..
        }) => Err(Handshake::Refused(reason)),
        Ok(other) => Err(Handshake::Foreign(unexpected(&other.message))),
        Err(WireError::Stopped) => Err(Handshake::Cancelled),
        Err(e @ WireError::Malformed(_)) => Err(Handshake::Foreign(e.to_string())),
        Err(e) => Err(Handshake::Unreachable(e.to_string())),
    }
}

pub(crate) fn unexpected(message: &Message) -> String {
    let text = format!("{message:?}");
    let short: String = text.chars().take(80).collect();
    format!("unexpected message {short}")
}

pub(crate) fn cancelled_error(ctx: &Ctx) -> QError {
    QError::Cancelled {
        stage: format!("{}/dist", ctx.scope()),
    }
}

/// The next frame that is not a heartbeat.
pub(crate) fn await_reply(
    stream: &mut TcpStream,
    watch: &Watch<'_>,
) -> std::result::Result<Frame, WireError> {
    loop {
        let frame = read_frame(stream, watch)?;
        if frame.message != Message::Heartbeat {
            return Ok(frame);
        }
    }
}

/// What the coordinator prepared, as a worker must report it back.
pub(crate) struct Handle<'a> {
    /// The handle's name, for the refusal.
    pub what: &'a str,
    /// Its task count.
    pub tasks: usize,
    /// Its fingerprint.
    pub fingerprint: u64,
}

/// The coordinator's own computation of a run of tasks: what a worker
/// computes, by the same function.
pub(crate) type Local<'a> = dyn Fn(&Ctx, Range<usize>) -> Result<Vec<Option<Partial>>> + Sync + 'a;

/// One split build's fixed description.
pub(crate) struct Pass<'a> {
    pub build: u64,
    /// Basis functions.
    pub nbf: usize,
    /// Densities, each with a `J` and a `K` slot.
    pub densities: usize,
    pub parts: Parts,
    pub tile_tasks: usize,
    /// Length of the task list.
    pub tasks: usize,
    /// What every worker is sent before its first tile.
    pub inputs: (Message, Vec<f64>),
    /// The tasks computed here.
    pub local: &'a Local<'a>,
}

enum Event {
    /// Worker `.0` returned tile `.1`.
    Tile(usize, usize, Option<Partial>),
    /// A worker thread is done: `Ok` when the queue ran dry, `Err` when its
    /// worker was lost.
    Finished(usize, std::result::Result<(), String>),
}

/// Execute one split build: tiles over the live workers, folded in tile
/// order; what no worker returns, computed here.
// One scope: the worker threads and the fold share its borrows.
#[allow(clippy::too_many_lines)]
pub(crate) fn execute(ctx: &Ctx, session: &mut Session, pass: &Pass<'_>) -> Result<Partial> {
    ctx.check_cancelled()?;
    let n = pass.nbf;
    let nd = pass.densities;
    let count = pass.tasks;
    let tiles = count.div_ceil(pass.tile_tasks);
    let live = session.live();
    // Scheduling only: how many tiles a request carries never reaches the
    // arithmetic, which is fixed per tile.
    let batch = (tiles / (4 * live.max(1))).clamp(1, 64);
    let queue: Mutex<VecDeque<Range<usize>>> = Mutex::new(
        (0..tiles)
            .step_by(batch)
            .map(|t| t..(t + batch).min(tiles))
            .collect(),
    );
    let (density_message, density_payload) = (&pass.inputs.0, &pass.inputs.1);
    let stop = AtomicBool::new(false);
    let timeouts = session.timeouts;
    let (events, inbox) = mpsc::channel::<Event>();

    let mut total = Partial::zeros(n, nd, pass.parts);
    let mut slots: BTreeMap<usize, Option<Partial>> = BTreeMap::new();
    let mut next = 0usize;
    let mut returned = vec![0u64; session.links.len()];
    let mut lost: Vec<(usize, String)> = Vec::new();
    let mut local = 0u64;
    let tile_bytes = (2 * nd * n * n * size_of::<f64>()) as u64;

    let outcome: Result<()> = std::thread::scope(|scope| {
        let mut running = 0usize;
        for (index, link) in session.links.iter_mut().enumerate() {
            let Some(link) = link.as_mut() else { continue };
            running += 1;
            let events = events.clone();
            let (queue, stop) = (&queue, &stop);
            scope.spawn(move || {
                let result = drive(
                    link,
                    pass,
                    timeouts,
                    queue,
                    stop,
                    density_message,
                    density_payload,
                    n,
                    nd,
                    &|tile, partial| {
                        let _ = events.send(Event::Tile(index, tile, partial));
                    },
                );
                let _ = events.send(Event::Finished(index, result));
            });
        }
        drop(events);

        let fold_ready = |slots: &mut BTreeMap<usize, Option<Partial>>,
                          next: &mut usize,
                          total: &mut Partial|
         -> Result<()> {
            while let Some(partial) = slots.remove(next) {
                if let Some(partial) = partial {
                    total.add(&partial)?;
                }
                *next += 1;
            }
            Ok(())
        };

        while next < tiles {
            if ctx.cancel_token().is_cancelled() {
                stop.store(true, Ordering::Relaxed);
                return Err(cancelled_error(ctx));
            }
            if running == 0 {
                // No worker left: compute what remains here, in queue order.
                let Some(range) = queue.lock().map_err(poisoned)?.pop_front() else {
                    return Err(QError::Internal {
                        location: "dist::coordinator::execute".into(),
                        message: format!("tile {next} of {tiles} was never computed"),
                    });
                };
                for (tile, partial) in local_tiles(ctx, pass, range)? {
                    slots.insert(tile, partial);
                    local += 1;
                }
                fold_ready(&mut slots, &mut next, &mut total)?;
                continue;
            }
            match inbox.recv_timeout(SLICE) {
                Ok(Event::Tile(worker, tile, partial)) => {
                    returned[worker] += 1;
                    if tile != next && partial.is_some() {
                        let buffered = slots.values().flatten().count() as u64 + 1;
                        ctx.memory().check(buffered * tile_bytes)?;
                    }
                    slots.insert(tile, partial);
                    fold_ready(&mut slots, &mut next, &mut total)?;
                }
                Ok(Event::Finished(index, result)) => {
                    running -= 1;
                    match result {
                        Ok(()) => {}
                        Err(reason) => lost.push((index, reason)),
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => running = 0,
            }
        }
        stop.store(true, Ordering::Relaxed);
        Ok(())
    });
    // Every thread has ended; count what each returned and drop the lost.
    while let Ok(event) = inbox.try_recv() {
        if let Event::Finished(index, Err(reason)) = event {
            lost.push((index, reason));
        }
    }
    for (count, (_, total)) in returned.iter().zip(session.ledger.tiles_remote.iter_mut()) {
        *total += count;
    }
    for (index, reason) in lost {
        session.drop_link(index, pass.build, reason);
    }
    session.ledger.tiles_local += local;
    session.ledger.builds += 1;
    outcome?;
    Ok(total)
}

fn poisoned<T>(_: std::sync::PoisonError<T>) -> QError {
    QError::Internal {
        location: "dist::coordinator".into(),
        message: "the tile queue lock was poisoned".into(),
    }
}

/// Tiles `range`, computed here by the function a worker calls.
fn local_tiles(
    ctx: &Ctx,
    pass: &Pass<'_>,
    range: Range<usize>,
) -> Result<Vec<(usize, Option<Partial>)>> {
    let per = pass.tile_tasks;
    let tasks = range.start * per..(range.end * per).min(pass.tasks);
    let partials = (pass.local)(ctx, tasks)?;
    let mut out = Vec::with_capacity(range.len());
    for (k, tile) in partials.chunks(per).enumerate() {
        let mut sum: Option<Partial> = None;
        for partial in tile.iter().flatten() {
            sum.get_or_insert_with(|| Partial::zeros(pass.nbf, pass.densities, pass.parts))
                .add(partial)?;
        }
        out.push((range.start + k, sum));
    }
    Ok(out)
}

/// One worker's side of a build: send the densities, then take runs of tiles
/// from the queue until it is empty. On any failure the run in hand goes
/// back to the front of the queue and the worker is reported lost.
#[allow(clippy::too_many_arguments)]
fn drive(
    link: &mut Link,
    pass: &Pass<'_>,
    timeouts: Timeouts,
    queue: &Mutex<VecDeque<Range<usize>>>,
    stop: &AtomicBool,
    density_message: &Message,
    density_payload: &[f64],
    n: usize,
    nd: usize,
    deliver: &dyn Fn(usize, Option<Partial>),
) -> std::result::Result<(), String> {
    write_frame(&mut link.stream, density_message, density_payload)
        .map_err(|e| format!("sending the densities: {e}"))?;
    let halted = || stop.load(Ordering::Relaxed);
    let watch = Watch {
        silence: Some(timeouts.silence),
        stop: &halted,
    };
    loop {
        if halted() {
            return Ok(());
        }
        let Some(range) = queue.lock().ok().and_then(|mut q| q.pop_front()) else {
            return Ok(());
        };
        let give_back = |reason: String| {
            if let Ok(mut q) = queue.lock() {
                q.push_front(range.clone());
            }
            reason
        };
        let work = Message::Work {
            build: pass.build,
            first_tile: range.start as u64,
            tiles: range.len() as u64,
            tile_tasks: pass.tile_tasks as u64,
        };
        if let Err(e) = write_frame(&mut link.stream, &work, &[]) {
            return Err(give_back(format!("sending work: {e}")));
        }
        let frame = match await_reply(&mut link.stream, &watch) {
            Ok(frame) => frame,
            Err(WireError::Stopped) => {
                // The reply is still coming; this connection is out of step.
                return Err(give_back("stopped with work in flight".into()));
            }
            Err(e) => return Err(give_back(e.to_string())),
        };
        let tiles = match decode_tiles(frame, pass, &range, n, nd) {
            Ok(tiles) => tiles,
            Err(reason) => return Err(give_back(reason)),
        };
        for (tile, partial) in tiles {
            deliver(tile, partial);
        }
    }
}

fn decode_tiles(
    frame: Frame,
    pass: &Pass<'_>,
    range: &Range<usize>,
    n: usize,
    nd: usize,
) -> std::result::Result<Vec<(usize, Option<Partial>)>, String> {
    let (build, first_tile, present) = match frame.message {
        Message::Tiles {
            build,
            first_tile,
            present,
        } => (build, first_tile, present),
        Message::Failed { message } => return Err(format!("the worker failed: {message}")),
        other => return Err(unexpected(&other)),
    };
    if build != pass.build || first_tile != range.start as u64 || present.len() != range.len() {
        return Err(format!(
            "tiles for build {build} from {first_tile} ({} of them) answer a request for build \
             {} from {} ({})",
            present.len(),
            pass.build,
            range.start,
            range.len()
        ));
    }
    let size = Partial::zeros(n, nd, pass.parts).values().count();
    let held = present.iter().filter(|&&p| p).count();
    if frame.payload.len() != held * size {
        return Err(format!(
            "{} values for {held} tiles of {size}",
            frame.payload.len()
        ));
    }
    let mut chunks = frame.payload.chunks_exact(size.max(1));
    present
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            let partial = if p {
                let values = chunks.next().ok_or("short payload")?;
                Some(Partial::from_values(n, nd, pass.parts, values).map_err(|e| e.to_string())?)
            } else {
                None
            };
            Ok((range.start + k, partial))
        })
        .collect()
}
