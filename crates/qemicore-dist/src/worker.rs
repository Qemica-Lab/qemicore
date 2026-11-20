//! The worker: a process that computes the tiles a coordinator sends it.
//!
//! A worker holds no calculation of its own. It accepts one coordinator at a
//! time, checks the protocol version and the session token of its
//! [`Message::Hello`], prepares the integral-direct handle of each problem it
//! is sent, and answers every [`Message::Work`] with the tiles' partial `J`
//! and `K`, sending a heartbeat while it computes so the coordinator can tell
//! a long tile from a dead worker. When the coordinator goes away the worker
//! goes back to accepting.
//!
//! A density-fitted problem is prepared the same way: the worker fits the
//! orbital basis over the auxiliary one itself and reports the tensor's
//! fingerprint; its tasks are the auxiliary functions (`crate::df`).
//!
//! A worker also holds one shard of a sharded statevector at a time
//! (`crate::statevector`): it opens it on request, applies the steps and pair
//! updates it is sent with the in-process simulator's kernels, returns its
//! amplitudes or its reduction-grain partials when asked, and frees the shard
//! when the run is closed or the coordinator leaves. For a run with links
//! between workers it opens a listener of its own, links with the other
//! ranks the coordinator names, and exchanges amplitudes with them directly;
//! for a run with checkpoints it keeps a snapshot of its shard and of one
//! buddy's.
//!
//! What a worker computes is a pure function of the problem, the densities
//! and the tile: [`Direct::task_partials`] over the tile's tasks, folded in
//! task order. It does not depend on which worker computes it, how many
//! threads the worker has, or which other tiles it computed before.
//!
//! # Faults on purpose
//!
//! [`Fault`] makes a worker fail at a chosen point — drop its connection
//! after answering some requests, or stop answering while keeping the
//! connection open — so the coordinator's recovery is tested on the same
//! code path a crashed or hung node takes. It is off unless asked for.

use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Duration;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::df::Fitted;
use qemicore_ints::direct::tasks::{Partial, Parts};
use qemicore_ints::{Direct, Screening};
use qemicore_tensor::dense::Matrix;

use crate::token::SessionToken;
use crate::wire::{
    Frame, Message, PROTOCOL_VERSION, Refusal, SLICE, Watch, WireError, decode_basis,
    decode_fitted, read_frame, write_frame,
};

/// How long a worker waits for a coordinator's first message.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// A failure injected on purpose, for testing recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// Answer `after` work requests, then drop the connection on the next one
    /// without answering it, and stop serving: a crash in the middle of a
    /// build. A sharded-statevector request other than opening or closing a
    /// shard counts as a work request.
    Abandon {
        /// Work requests answered first.
        after: u32,
    },
    /// Answer `after` work requests, then stop answering and stop sending
    /// heartbeats while keeping the connection open, until cancelled: a hung
    /// node.
    Stall {
        /// Work requests answered first.
        after: u32,
    },
}

/// What a worker is started with.
#[derive(Debug, Clone)]
pub struct WorkerOptions {
    /// The token a coordinator must present.
    pub token: SessionToken,
    /// An injected failure; `None` in normal use.
    pub fault: Option<Fault>,
}

/// Serve coordinators on `listener` until `ctx` is cancelled.
///
/// One coordinator at a time: a second one connecting while a session runs
/// waits in the listen backlog and gives up after its handshake timeout.
///
/// # Errors
/// [`QError::Cancelled`] when `ctx` is cancelled, which is how a worker
/// normally ends; [`QError::Io`] if the listener fails. Returns `Ok(())` only
/// when an injected [`Fault::Abandon`] has fired.
pub fn serve(listener: &TcpListener, options: &WorkerOptions, ctx: &Ctx) -> Result<()> {
    let io = |e: std::io::Error| QError::Io {
        path: format!("worker listener {:?}", listener.local_addr().ok()),
        message: e.to_string(),
    };
    listener.set_nonblocking(true).map_err(io)?;
    let mut answered = 0u32;
    loop {
        ctx.check_cancelled()?;
        match listener.accept() {
            Ok((stream, _)) => {
                if let Ended::Faulted = session(&stream, options, ctx, &mut answered)? {
                    return Ok(());
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(SLICE);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io(e)),
        }
    }
}

enum Ended {
    /// The coordinator left, or the connection broke: accept the next one.
    Session,
    /// An injected abandonment fired.
    Faulted,
}

/// The prepared handle of the current problem.
struct Prepared {
    problem: u64,
    handle: Prepare,
}

/// What a problem prepared.
enum Prepare {
    /// The integral-direct handle, boxed: it is several times the size of
    /// the fitted one.
    Direct(Box<Direct>),
    /// The fitted three-index tensor.
    Fitted(Fitted),
}

impl Prepared {
    fn nbf(&self) -> usize {
        match &self.handle {
            Prepare::Direct(direct) => direct.nbf(),
            Prepare::Fitted(fitted) => fitted.nbf,
        }
    }

    fn task_count(&self) -> usize {
        match &self.handle {
            Prepare::Direct(direct) => direct.task_count(),
            Prepare::Fitted(fitted) => fitted.naux,
        }
    }
}

/// The inputs of the current build.
struct Build {
    id: u64,
    problem: u64,
    densities: Vec<Matrix<f64>>,
    parts: Parts,
    /// For a fitted build, how its exchange is formed; `None` for a direct
    /// one.
    fitted: Option<FittedInputs>,
}

/// The exchange inputs of a fitted build.
pub(crate) enum FittedInputs {
    /// Per density, the factor's values and signs.
    Factors(Vec<(Vec<f64>, Vec<f64>)>),
    /// The general exchange of the densities.
    General,
    /// No exchange.
    None,
}

/// One coordinator's session. Connection-level failures end the session, not
/// the worker; only cancellation and an injected abandonment end the worker.
// One dispatch over every message of the protocol.
#[allow(clippy::too_many_lines)]
fn session(
    stream: &TcpStream,
    options: &WorkerOptions,
    ctx: &Ctx,
    answered: &mut u32,
) -> Result<Ended> {
    let cancelled = || ctx.cancel_token().is_cancelled();
    let Ok(mut reader) = configure(stream) else {
        return Ok(Ended::Session);
    };
    let Ok(writer) = stream.try_clone() else {
        return Ok(Ended::Session);
    };
    let writer = Mutex::new(writer);
    let heartbeat = match greet(&mut reader, &writer, options, ctx) {
        Ok(Some(heartbeat)) => heartbeat,
        Ok(None) => return Ok(Ended::Session),
        Err(e) => return Err(e),
    };
    let idle = Watch {
        silence: None,
        stop: &cancelled,
    };
    let mut prepared: Option<Prepared> = None;
    let mut build: Option<Build> = None;
    let mut station = crate::statevector::Station::new(stream.local_addr().ok().map(|a| a.ip()));
    loop {
        let frame = match read_frame(&mut reader, &idle) {
            Ok(frame) => frame,
            Err(WireError::Stopped) => return Err(cancelled_error(ctx)),
            Err(_) => return Ok(Ended::Session),
        };
        let reply = match frame.message {
            Message::Problem {
                problem,
                name,
                shells,
            } => with_heartbeats(&writer, heartbeat, || {
                let (ready, handle) = prepare(ctx, problem, &name, &shells, &frame.payload)?;
                prepared = Some(handle);
                Ok((ready, Vec::new()))
            }),
            Message::FittedProblem {
                problem,
                name,
                shells,
                auxiliary_name,
                auxiliary_shells,
            } => with_heartbeats(&writer, heartbeat, || {
                let (ready, handle) = prepare_fitted(
                    ctx,
                    problem,
                    (&name, &shells),
                    (&auxiliary_name, &auxiliary_shells),
                    &frame.payload,
                )?;
                prepared = Some(handle);
                Ok((ready, Vec::new()))
            }),
            Message::Density {
                build: id,
                problem,
                densities,
                coulomb,
                exchange,
            } => {
                // No reply: the work requests that follow answer for it.
                build = decode_densities(prepared.as_ref(), id, problem, densities, &frame.payload)
                    .map(|(densities, _)| Build {
                        id,
                        problem,
                        densities,
                        parts: Parts { coulomb, exchange },
                        fitted: None,
                    });
                continue;
            }
            Message::FittedInputs {
                build: id,
                problem,
                densities,
                coulomb,
                exchange,
            } => {
                build = decode_densities(prepared.as_ref(), id, problem, densities, &frame.payload)
                    .and_then(|(densities, rest)| {
                        let n = prepared.as_ref().map_or(0, Prepared::nbf);
                        let fitted = decode_factors(&exchange, n, densities.len(), rest)?;
                        Some(Build {
                            id,
                            problem,
                            densities,
                            parts: Parts {
                                coulomb,
                                exchange: !matches!(fitted, FittedInputs::None),
                            },
                            fitted: Some(fitted),
                        })
                    });
                continue;
            }
            Message::Work {
                build: id,
                first_tile,
                tiles,
                tile_tasks,
            } => {
                if let Some(end) = injected(options, *answered, ctx) {
                    return end;
                }
                *answered += 1;
                with_heartbeats(&writer, heartbeat, || {
                    work(
                        ctx,
                        prepared.as_ref(),
                        build.as_ref(),
                        id,
                        first_tile,
                        tiles,
                        tile_tasks,
                    )
                })
            }
            Message::Bye => return Ok(Ended::Session),
            message @ (Message::ShardOpen { .. }
            | Message::ShardSteps { .. }
            | Message::ShardFetch { .. }
            | Message::ShardPair { .. }
            | Message::ShardReduce { .. }
            | Message::ShardClose { .. }
            | Message::ShardPeerListen { .. }
            | Message::ShardPeerTable { .. }
            | Message::ShardPeerPair { .. }
            | Message::ShardSwap { .. }
            | Message::ShardPeerSwap { .. }
            | Message::ShardPeerReduce { .. }
            | Message::ShardCheckpoint { .. }
            | Message::ShardKeep { .. }
            | Message::ShardSnapshot { .. }
            | Message::ShardRelease { .. }
            | Message::ShardRestore { .. }) => {
                if matches!(
                    message,
                    Message::ShardClose { .. } | Message::ShardRelease { .. }
                ) {
                    let _ = station.serve(ctx, message, &[]);
                    continue;
                }
                if crate::statevector::is_work(&message) {
                    if let Some(end) = injected(options, *answered, ctx) {
                        return end;
                    }
                    *answered += 1;
                }
                with_heartbeats(&writer, heartbeat, || {
                    station
                        .serve(ctx, message, &frame.payload)
                        .unwrap_or_else(|| Err("the request takes no reply".into()))
                })
            }
            // A coordinator never sends these; ignore rather than guess.
            Message::Hello { .. }
            | Message::Welcome { .. }
            | Message::Refused { .. }
            | Message::Ready { .. }
            | Message::Tiles { .. }
            | Message::Failed { .. }
            | Message::Heartbeat => continue,
            Message::ShardDone { .. }
            | Message::ShardData { .. }
            | Message::ShardPartials { .. }
            | Message::ShardPeerAddress { .. }
            | Message::ShardPeerLost { .. }
            | Message::PeerHello { .. }
            | Message::PeerWelcome { .. }
            | Message::PeerRefused { .. }
            | Message::PeerData { .. } => {
                continue;
            }
        };
        let sent = match reply {
            Ok((message, payload)) => send(&writer, &message, &payload),
            Err(message) => send(&writer, &Message::Failed { message }, &[]),
        };
        if sent.is_err() {
            return Ok(Ended::Session);
        }
        if ctx.cancel_token().is_cancelled() {
            return Err(cancelled_error(ctx));
        }
    }
}

/// The end an injected fault makes of the session, before the next work
/// request is answered; `None` when no fault fires.
fn injected(options: &WorkerOptions, answered: u32, ctx: &Ctx) -> Option<Result<Ended>> {
    match options.fault {
        Some(Fault::Abandon { after }) if answered >= after => Some(Ok(Ended::Faulted)),
        Some(Fault::Stall { after }) if answered >= after => {
            while !ctx.cancel_token().is_cancelled() {
                std::thread::sleep(SLICE);
            }
            Some(Err(cancelled_error(ctx)))
        }
        _ => None,
    }
}

/// The handshake: the heartbeat interval asked for, or `None` when the
/// session was refused or the peer is not a coordinator of this protocol.
fn greet(
    reader: &mut TcpStream,
    writer: &Mutex<TcpStream>,
    options: &WorkerOptions,
    ctx: &Ctx,
) -> Result<Option<Duration>> {
    let cancelled = || ctx.cancel_token().is_cancelled();
    let handshake = Watch {
        silence: Some(HANDSHAKE_TIMEOUT),
        stop: &cancelled,
    };
    match read_frame(reader, &handshake) {
        Ok(Frame {
            message:
                Message::Hello {
                    protocol,
                    token,
                    heartbeat_ms,
                    ..
                },
            ..
        }) => {
            let refusal = if protocol != PROTOCOL_VERSION {
                Some(Refusal::ProtocolVersion {
                    worker: PROTOCOL_VERSION,
                    coordinator: protocol,
                })
            } else if !options.token.matches(&token) {
                Some(Refusal::Token)
            } else {
                None
            };
            if let Some(reason) = refusal {
                let _ = send(writer, &Message::Refused { reason }, &[]);
                return Ok(None);
            }
            let welcome = Message::Welcome {
                protocol: PROTOCOL_VERSION,
                version: env!("CARGO_PKG_VERSION").into(),
                pid: std::process::id(),
            };
            if send(writer, &welcome, &[]).is_err() {
                return Ok(None);
            }
            Ok(Some(Duration::from_millis(heartbeat_ms.max(1))))
        }
        Err(WireError::Stopped) => Err(cancelled_error(ctx)),
        // Anything else first is not a coordinator of this protocol.
        Ok(_) | Err(_) => Ok(None),
    }
}

/// The integral-direct handle of a problem, and the reply that reports it.
fn prepare(
    ctx: &Ctx,
    problem: u64,
    name: &str,
    shells: &[crate::wire::ShellHeader],
    payload: &[f64],
) -> std::result::Result<(Message, Prepared), String> {
    let (basis, threshold) = decode_basis(name, shells, payload).map_err(|e| e.to_string())?;
    let direct = Direct::new(ctx, &basis, Screening { threshold }).map_err(|e| e.to_string())?;
    let ready = Message::Ready {
        problem,
        tasks: direct.task_count() as u64,
        fingerprint: direct.fingerprint(),
    };
    Ok((
        ready,
        Prepared {
            problem,
            handle: Prepare::Direct(Box::new(direct)),
        },
    ))
}

/// The fitted tensor of a density-fitted problem, and the reply that reports
/// it.
fn prepare_fitted(
    ctx: &Ctx,
    problem: u64,
    orbital: (&str, &[crate::wire::ShellHeader]),
    auxiliary: (&str, &[crate::wire::ShellHeader]),
    payload: &[f64],
) -> std::result::Result<(Message, Prepared), String> {
    let (basis, auxiliary) =
        decode_fitted(orbital, auxiliary, payload).map_err(|e| e.to_string())?;
    let fitted = qemicore_ints::df::fit(ctx, &basis, &auxiliary).map_err(|e| e.to_string())?;
    let ready = Message::Ready {
        problem,
        tasks: fitted.naux as u64,
        fingerprint: qemicore_ints::rij::tasks::fingerprint(&fitted),
    };
    Ok((
        ready,
        Prepared {
            problem,
            handle: Prepare::Fitted(fitted),
        },
    ))
}

/// The terms of a fitted build's tasks, one per auxiliary function.
fn fitted_partials(
    ctx: &Ctx,
    fitted: &Fitted,
    build: &Build,
    inputs: &FittedInputs,
    tasks: std::ops::Range<usize>,
) -> std::result::Result<Vec<Option<Partial>>, String> {
    use qemicore_ints::rij::tasks::{Exchange, Factor, aux_partials};
    let densities: Vec<&Matrix<f64>> = build.densities.iter().collect();
    let factors: Vec<Factor> = match inputs {
        FittedInputs::Factors(factors) => factors
            .iter()
            .map(|(values, signs)| Factor::from_parts(fitted.nbf, values.clone(), signs.clone()))
            .collect::<Result<_>>()
            .map_err(|e| e.to_string())?,
        FittedInputs::General | FittedInputs::None => Vec::new(),
    };
    let exchange = match inputs {
        FittedInputs::Factors(_) => Exchange::Factors(&factors),
        FittedInputs::General | FittedInputs::None => Exchange::General,
    };
    aux_partials(ctx, fitted, &densities, build.parts, exchange, tasks)
        .map(|terms| terms.into_iter().map(Some).collect())
        .map_err(|e| e.to_string())
}

/// The factors of a fitted build from the rest of its payload.
fn decode_factors(
    exchange: &crate::wire::FittedExchange,
    n: usize,
    densities: usize,
    rest: &[f64],
) -> Option<FittedInputs> {
    use crate::wire::FittedExchange;
    match exchange {
        FittedExchange::None => rest.is_empty().then_some(FittedInputs::None),
        FittedExchange::General => rest.is_empty().then_some(FittedInputs::General),
        FittedExchange::Factors { columns } => {
            if columns.len() != densities {
                return None;
            }
            let mut rest = rest;
            let mut out = Vec::with_capacity(columns.len());
            for &m in columns {
                let m = usize::try_from(m).ok()?;
                let need = n.checked_mul(m)?.checked_add(m)?;
                if rest.len() < need {
                    return None;
                }
                let (this, tail) = rest.split_at(need);
                rest = tail;
                out.push((this[..n * m].to_vec(), this[n * m..].to_vec()));
            }
            rest.is_empty().then_some(FittedInputs::Factors(out))
        }
    }
}

fn cancelled_error(ctx: &Ctx) -> QError {
    QError::Cancelled {
        stage: ctx.scope().to_string(),
    }
}

/// Blocking mode with the sliced read timeout and a write timeout.
fn configure(stream: &TcpStream) -> std::io::Result<TcpStream> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(SLICE))?;
    stream.set_write_timeout(Some(Duration::from_mins(1)))?;
    stream.try_clone()
}

fn send(writer: &Mutex<TcpStream>, message: &Message, payload: &[f64]) -> Result<(), WireError> {
    let mut stream = writer
        .lock()
        .map_err(|_| WireError::Malformed("writer lock poisoned".into()))?;
    write_frame(&mut *stream, message, payload)
}

type Reply = std::result::Result<(Message, Vec<f64>), String>;

/// Run `compute` while a second thread sends a heartbeat every `interval`.
/// The heartbeat thread waits on a channel, so it ends the moment the
/// computation does rather than at its next tick.
fn with_heartbeats(
    writer: &Mutex<TcpStream>,
    interval: Duration,
    compute: impl FnOnce() -> Reply,
) -> Reply {
    let (done, wait) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(interval) {
                if send(writer, &Message::Heartbeat, &[]).is_err() {
                    return;
                }
            }
        });
        let reply = compute();
        drop(done);
        reply
    })
}

/// The densities at the head of a build's payload, and the rest of it.
fn decode_densities<'p>(
    prepared: Option<&Prepared>,
    build: u64,
    problem: u64,
    count: u64,
    payload: &'p [f64],
) -> Option<(Vec<Matrix<f64>>, &'p [f64])> {
    let prepared = prepared.filter(|p| p.problem == problem)?;
    let n = prepared.nbf();
    let count = usize::try_from(count).ok()?;
    if payload.len() < count * n * n || build == 0 {
        return None;
    }
    let (head, rest) = payload.split_at(count * n * n);
    Some((
        head.chunks_exact(n * n)
            .map(|flat| {
                let mut m = Matrix::zeros(n, n);
                for i in 0..n {
                    for j in 0..n {
                        m.set(i, j, flat[i * n + j]);
                    }
                }
                m
            })
            .collect(),
        rest,
    ))
}

/// The tiles of one work request: each tile's tasks digested, then folded in
/// task order from zero.
fn work(
    ctx: &Ctx,
    prepared: Option<&Prepared>,
    build: Option<&Build>,
    id: u64,
    first_tile: u64,
    tiles: u64,
    tile_tasks: u64,
) -> Reply {
    let build = build
        .filter(|b| b.id == id)
        .ok_or_else(|| format!("work for build {id} arrived without its densities"))?;
    let prepared = prepared
        .filter(|p| p.problem == build.problem)
        .ok_or_else(|| format!("work for problem {} that is not prepared", build.problem))?;
    let as_usize = |v: u64| usize::try_from(v).map_err(|e| e.to_string());
    let (first, tiles, per) = (
        as_usize(first_tile)?,
        as_usize(tiles)?,
        as_usize(tile_tasks)?,
    );
    if per == 0 {
        return Err("a tile of zero tasks".into());
    }
    let count = prepared.task_count();
    let start = first * per;
    let end = ((first + tiles) * per).min(count);
    if start >= end {
        return Err(format!("tiles {first}..{} hold no task", first + tiles));
    }
    let densities: Vec<&Matrix<f64>> = build.densities.iter().collect();
    let partials = match (&prepared.handle, &build.fitted) {
        (Prepare::Direct(direct), None) => direct
            .task_partials(ctx, &densities, build.parts, start..end)
            .map_err(|e| e.to_string())?,
        (Prepare::Fitted(fitted), Some(inputs)) => {
            fitted_partials(ctx, fitted, build, inputs, start..end)?
        }
        _ => {
            return Err(format!(
                "build {id} does not match the kind of problem {}",
                build.problem
            ));
        }
    };
    let n = prepared.nbf();
    let mut present = Vec::with_capacity(tiles);
    let mut payload = Vec::new();
    for tile in partials.chunks(per) {
        let mut sum: Option<Partial> = None;
        for partial in tile.iter().flatten() {
            sum.get_or_insert_with(|| Partial::zeros(n, densities.len(), build.parts))
                .add(partial)
                .map_err(|e| e.to_string())?;
        }
        present.push(sum.is_some());
        if let Some(sum) = sum {
            payload.extend(sum.values());
        }
    }
    Ok((
        Message::Tiles {
            build: id,
            first_tile,
            present,
        },
        payload,
    ))
}
