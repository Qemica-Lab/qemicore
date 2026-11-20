//! Links between the workers of one sharded run.
//!
//! With [`Exchange::Peer`](super::Exchange::Peer) a mixing step on a sharded
//! qubit no longer passes through the coordinator: the two partner shards
//! trade their amplitudes over a TCP link of their own, and the coordinator
//! only says which step to take. This module is the worker's side of those
//! links.
//!
//! # Setting them up
//!
//! For each run the coordinator asks every worker to listen on the interface
//! the coordinator reached it on ([`listen`]), collects the addresses, and
//! hands every worker the whole table with a fresh link token
//! ([`crate::wire::Message::ShardPeerTable`]). Every worker then [`link`]s:
//!
//! 1. connect to every **higher** rank and send a
//!    [`Message::PeerHello`] — the protocol version, the token, the run and
//!    its own rank — without waiting for the answer;
//! 2. accept from every **lower** rank, and admit a connection only when its
//!    hello carries this protocol, the token, this run and a lower rank not
//!    yet linked, *and* comes from the address the coordinator listed for that
//!    rank; anything else is answered with a named [`PeerRefusal`] and the
//!    worker keeps accepting until its silence limit;
//! 3. read every higher rank's answer.
//!
//! Step 1 never blocks (a connection is complete in the listen backlog and a
//! hello fits in the socket buffer), step 2 waits only on step 1 of lower
//! ranks, and step 3 only on step 2 of higher ones, so no two workers wait on
//! each other. The listener is closed once the links are up: nothing can join
//! a run afterwards.
//!
//! The link token is drawn per run by the coordinator (`SessionToken`), so a
//! stale worker of an earlier run cannot join a later one. Like the session
//! token it is a guard against cross-talk, travelling in clear text; it is
//! not authentication.
//!
//! # Trading
//!
//! A trade ([`Links::trade`]) writes this side's amplitudes on a second
//! thread while reading the partner's on this one, so two partners that both
//! write a large shard cannot block each other on full socket buffers. A link
//! that closes, stays silent past the limit or answers with something else
//! is reported as the loss of the **partner** ([`PeerError::Lost`]), which the
//! coordinator turns into that worker being dropped, not this one.

use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use qemicore_common::ctx::Ctx;
use qemicore_ops::Complex;

use super::holder::{complex, pairs};
use crate::token::SessionToken;
use crate::wire::{
    Frame, Message, PROTOCOL_VERSION, PeerRefusal, SLICE, Watch, WireError, read_frame, write_frame,
};

/// Why a link operation failed.
#[derive(Debug)]
pub(crate) enum PeerError {
    /// The link to this rank failed: the partner is lost.
    Lost(usize, String),
    /// Anything else: a refusal or a malformed request.
    Other(String),
}

impl PeerError {
    /// The reply this failure makes to the coordinator.
    pub(crate) fn reply(self, run: u64) -> (Message, Vec<f64>) {
        match self {
            Self::Lost(rank, reason) => (
                Message::ShardPeerLost {
                    run,
                    rank: rank as u64,
                    reason,
                },
                Vec::new(),
            ),
            Self::Other(message) => (Message::Failed { message }, Vec::new()),
        }
    }
}

/// A run's links, by partner rank.
#[derive(Debug)]
pub(crate) struct Links {
    pub(crate) run: u64,
    streams: BTreeMap<usize, TcpStream>,
    silence: Duration,
}

/// What a worker links with.
pub(crate) struct Plan<'a> {
    pub(crate) run: u64,
    pub(crate) rank: usize,
    pub(crate) token: &'a SessionToken,
    pub(crate) addresses: &'a [SocketAddr],
    pub(crate) silence: Duration,
}

/// A listener on `ip`, any port, for the links of one run.
pub(crate) fn listen(ip: IpAddr) -> std::io::Result<TcpListener> {
    let listener = TcpListener::bind(SocketAddr::new(ip, 0))?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

fn configure(stream: &TcpStream, silence: Duration) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(SLICE))?;
    stream.set_write_timeout(Some(silence.max(Duration::from_secs(1))))
}

/// Link with every other rank of `plan`, as the module docs describe.
///
/// # Errors
/// [`PeerError::Lost`] naming a rank that could not be reached, did not
/// connect in time or broke its link; [`PeerError::Other`] for a refusal.
pub(crate) fn link(ctx: &Ctx, listener: &TcpListener, plan: &Plan<'_>) -> Result<Links, PeerError> {
    let ranks = plan.addresses.len();
    if plan.rank >= ranks {
        return Err(PeerError::Other(format!(
            "rank {} in a table of {ranks}",
            plan.rank
        )));
    }
    let mut streams = BTreeMap::new();
    // 1. Connect to every higher rank and say who is asking.
    for (rank, address) in plan.addresses.iter().enumerate().skip(plan.rank + 1) {
        let lost = |e: &dyn std::fmt::Display| PeerError::Lost(rank, format!("linking: {e}"));
        let mut stream = TcpStream::connect_timeout(address, plan.silence).map_err(|e| lost(&e))?;
        configure(&stream, plan.silence).map_err(|e| lost(&e))?;
        let hello = Message::PeerHello {
            protocol: PROTOCOL_VERSION,
            token: plan.token.to_hex(),
            run: plan.run,
            rank: plan.rank as u64,
        };
        write_frame(&mut stream, &hello, &[]).map_err(|e| lost(&e))?;
        streams.insert(rank, stream);
    }
    // 2. Accept every lower rank, from its listed address only.
    let mut awaited: Vec<usize> = (0..plan.rank).collect();
    let deadline = Instant::now() + plan.silence;
    while let Some(&first) = awaited.first() {
        if ctx.cancel_token().is_cancelled() {
            return Err(PeerError::Other("cancelled while linking".into()));
        }
        match listener.accept() {
            Ok((stream, from)) => {
                if let Some(rank) = admit(stream.try_clone().ok(), from, plan, &awaited) {
                    awaited.retain(|&r| r != rank);
                    streams.insert(rank, stream);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() > deadline {
                    return Err(PeerError::Lost(
                        first,
                        format!(
                            "no link from rank {first} within {} ms",
                            plan.silence.as_millis()
                        ),
                    ));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(PeerError::Other(format!("accepting links: {e}"))),
        }
    }
    // 3. Every higher rank's answer.
    let stop = || ctx.cancel_token().is_cancelled();
    let watch = Watch {
        silence: Some(plan.silence),
        stop: &stop,
    };
    for rank in plan.rank + 1..ranks {
        let Some(stream) = streams.get_mut(&rank) else {
            continue;
        };
        match read_frame(stream, &watch) {
            Ok(Frame {
                message: Message::PeerWelcome { run, rank: r },
                ..
            }) if run == plan.run && r == rank as u64 => {}
            Ok(Frame {
                message: Message::PeerRefused { reason },
                ..
            }) => {
                return Err(PeerError::Other(format!(
                    "rank {rank} refused the link: {reason}"
                )));
            }
            Ok(other) => {
                return Err(PeerError::Lost(
                    rank,
                    crate::coordinator::unexpected(&other.message),
                ));
            }
            Err(e) => return Err(PeerError::Lost(rank, format!("linking: {e}"))),
        }
    }
    Ok(Links {
        run: plan.run,
        streams,
        silence: plan.silence,
    })
}

/// Read one connection's hello and admit or refuse it; the admitted rank.
fn admit(
    stream: Option<TcpStream>,
    from: SocketAddr,
    plan: &Plan<'_>,
    awaited: &[usize],
) -> Option<usize> {
    let mut stream = stream?;
    configure(&stream, plan.silence).ok()?;
    let watch = Watch {
        silence: Some(plan.silence),
        stop: &|| false,
    };
    let Ok(Frame {
        message:
            Message::PeerHello {
                protocol,
                token,
                run,
                rank,
            },
        ..
    }) = read_frame(&mut stream, &watch)
    else {
        return None;
    };
    let rank = usize::try_from(rank).unwrap_or(usize::MAX);
    let refusal = if protocol != PROTOCOL_VERSION {
        Some(PeerRefusal::ProtocolVersion {
            worker: PROTOCOL_VERSION,
            peer: protocol,
        })
    } else if !plan.token.matches(&token) {
        Some(PeerRefusal::Token)
    } else if run != plan.run {
        Some(PeerRefusal::Stranger {
            message: format!("a link for run {run} offered to run {}", plan.run),
        })
    } else if !awaited.contains(&rank) {
        Some(PeerRefusal::Stranger {
            message: format!(
                "rank {rank} is not a lower rank awaiting a link to rank {}",
                plan.rank
            ),
        })
    } else if plan.addresses[rank].ip() != from.ip() {
        Some(PeerRefusal::Stranger {
            message: format!(
                "rank {rank} connected from {} but was handed out at {}",
                from.ip(),
                plan.addresses[rank].ip()
            ),
        })
    } else {
        None
    };
    let reply = match &refusal {
        Some(reason) => Message::PeerRefused {
            reason: reason.clone(),
        },
        None => Message::PeerWelcome {
            run: plan.run,
            rank: plan.rank as u64,
        },
    };
    write_frame(&mut stream, &reply, &[]).ok()?;
    refusal.is_none().then_some(rank)
}

impl Links {
    /// Send `mine` to `partner` and receive its amplitudes, both at once.
    ///
    /// # Errors
    /// [`PeerError::Lost`] for a link that breaks, falls silent or answers
    /// out of step; [`PeerError::Other`] for a partner this run has no link
    /// to.
    pub(crate) fn trade(
        &mut self,
        ctx: &Ctx,
        partner: usize,
        mine: &[Complex],
    ) -> Result<Vec<Complex>, PeerError> {
        let run = self.run;
        let silence = self.silence;
        let stream = self
            .streams
            .get_mut(&partner)
            .ok_or_else(|| PeerError::Other(format!("no link to rank {partner}")))?;
        let lost = |e: &dyn std::fmt::Display| PeerError::Lost(partner, format!("trading: {e}"));
        let mut writer = stream.try_clone().map_err(|e| lost(&e))?;
        let payload = pairs(mine);
        let stop = || ctx.cancel_token().is_cancelled();
        let watch = Watch {
            silence: Some(silence),
            stop: &stop,
        };
        let (sent, received) = std::thread::scope(|scope| {
            let sender =
                scope.spawn(move || write_frame(&mut writer, &Message::PeerData { run }, &payload));
            let received = read_frame(stream, &watch);
            let sent = sender
                .join()
                .unwrap_or_else(|_| Err(WireError::Malformed("the sender panicked".into())));
            (sent, received)
        });
        sent.map_err(|e| lost(&e))?;
        match received {
            Ok(Frame {
                message: Message::PeerData { run: r },
                payload,
            }) if r == run => complex(&payload).map_err(|e| lost(&e)),
            Ok(other) => Err(lost(&crate::coordinator::unexpected(&other.message))),
            Err(e) => Err(lost(&e)),
        }
    }
}
