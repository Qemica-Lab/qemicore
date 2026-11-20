//! The wire protocol: framed messages over one TCP stream per worker.
//!
//! # A frame
//!
//! ```text
//! "QDST"                       4 bytes, every frame
//! header length  h             u32, little-endian
//! header                       h bytes of JSON: one Message
//! payload count  m             u64, little-endian
//! payload                      m × 8 bytes: f64::to_bits, little-endian
//! ```
//!
//! Structure travels as JSON, numbers that must come back to the bit travel
//! as their bit patterns. Nothing a worker computes with — an exponent, a
//! density element, a threshold — is ever written as decimal text, so the
//! round trip is exact by construction rather than by the care of a float
//! printer.
//!
//! The magic word on every frame is how a stream that is not this protocol
//! (an HTTP probe, a stale peer from another program) is told apart from a
//! malformed message of this one. Sizes are bounded before anything is
//! allocated: a header past [`MAX_HEADER_BYTES`] or a payload past
//! [`MAX_PAYLOAD_VALUES`] ends the connection.
//!
//! # Versioning
//!
//! [`PROTOCOL_VERSION`] is in the first message each side sends, and a
//! mismatch is refused by name ([`Refusal::ProtocolVersion`]). The first two
//! messages of a session ([`Message::Hello`], [`Message::Welcome`],
//! [`Message::Refused`]) keep their shape across versions so that the refusal
//! itself can always be read.
//!
//! # Waiting
//!
//! Reads run with a short socket timeout and resume where they stopped, so a
//! timeout in the middle of a frame loses nothing. Between slices the reader
//! asks whether it should stop (cancellation) and whether the peer has been
//! silent too long; any byte received counts as a sign of life, heartbeats
//! included.

use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use qemicore_basis::{BasisSet, Shell};
use qemicore_mol::Point;
use serde::{Deserialize, Serialize};

/// The protocol this build speaks. Version 2 added the sharded-statevector
/// messages (`Shard*`); version 3 the density-fitted build (`Fitted*`), the
/// worker-to-worker links of a sharded run (`ShardPeer*`, `Peer*`), qubit
/// remapping (`ShardSwap`, `ShardPeerSwap`) and shard checkpoints
/// (`ShardCheckpoint`, `ShardKeep`, `ShardSnapshot`, `ShardRelease`,
/// `ShardRestore`). A peer
/// of an earlier version is refused by name.
pub const PROTOCOL_VERSION: u32 = 3;

/// The first four bytes of every frame.
pub const MAGIC: [u8; 4] = *b"QDST";

/// Largest JSON header accepted.
pub const MAX_HEADER_BYTES: usize = 1 << 20;

/// Largest payload accepted, in values (2 GiB of `f64`).
pub const MAX_PAYLOAD_VALUES: u64 = 1 << 28;

/// One shell's structure; its numbers travel in the payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellHeader {
    /// Angular momentum.
    pub l: u32,
    /// Atom index.
    pub atom: u64,
    /// Real solid harmonics rather than Cartesian monomials.
    pub pure: bool,
    /// Number of primitives.
    pub primitives: u64,
}

/// Why a worker would not take a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "refusal", rename_all = "snake_case")]
pub enum Refusal {
    /// The two sides speak different protocol versions.
    ProtocolVersion {
        /// The worker's version.
        worker: u32,
        /// The coordinator's version.
        coordinator: u32,
    },
    /// The coordinator presented a different session token.
    Token,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ProtocolVersion {
                worker,
                coordinator,
            } => write!(
                f,
                "protocol version mismatch: the worker speaks version {worker}, the \
                 coordinator version {coordinator}"
            ),
            Self::Token => write!(
                f,
                "session token mismatch: the worker was started with a different token"
            ),
        }
    }
}

/// Why a worker would not take a link from another worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "refusal", rename_all = "snake_case")]
pub enum PeerRefusal {
    /// The two workers speak different protocol versions.
    ProtocolVersion {
        /// The accepting worker's version.
        worker: u32,
        /// The connecting worker's version.
        peer: u32,
    },
    /// The connecting worker presented another run's link token.
    Token,
    /// The token was right but the link is not one the coordinator handed
    /// out: another run, a rank this worker does not expect, or a connection
    /// from an address other than the one the coordinator gave for the rank.
    Stranger {
        /// What did not match.
        message: String,
    },
}

impl std::fmt::Display for PeerRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ProtocolVersion { worker, peer } => write!(
                f,
                "protocol version mismatch: this worker speaks version {worker}, the peer \
                 version {peer}"
            ),
            Self::Token => write!(f, "link token mismatch: the peer is not of this run"),
            Self::Stranger { message } => write!(f, "not a link of this run: {message}"),
        }
    }
}

/// How the exchange of a density-fitted build is formed, as it travels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "exchange", rename_all = "snake_case")]
pub enum FittedExchange {
    /// No exchange is accumulated.
    None,
    /// From each density's signed factor; the payload holds, after the
    /// densities, each factor's `nbf × m` values and `m` signs, with `m` per
    /// density listed here.
    Factors {
        /// Directions of each density's factor.
        columns: Vec<u64>,
    },
    /// From the densities themselves, no symmetry assumed.
    General,
}

/// One step of a sharded statevector as it travels; its kernel values
/// follow in the payload as `(re, im)` pairs — four for a matrix, two for a
/// diagonal, one for a phase or a rotation, none for an exchange. Target and
/// controls are in the whole register's numbering; each worker decides from
/// its rank what the step asks of its shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ShardOp {
    /// A general 2×2 kernel.
    Matrix {
        /// Target qubit.
        target: u64,
        /// Control mask.
        controls: u64,
    },
    /// A diagonal kernel.
    Diagonal {
        /// Target qubit.
        target: u64,
        /// Control mask.
        controls: u64,
    },
    /// A phase on the half with the target set.
    Phase {
        /// Target qubit.
        target: u64,
        /// Control mask.
        controls: u64,
    },
    /// The exchange of the two halves.
    Flip {
        /// Target qubit.
        target: u64,
        /// Control mask.
        controls: u64,
    },
    /// Every amplitude times one factor: the circuit's global phase.
    Rotate,
}

/// A reduction over a sharded statevector, returned as one partial per
/// reduction grain in grain order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reduction", rename_all = "snake_case")]
pub enum ShardReduction {
    /// `Σ|a|²`: one value per grain.
    Norm,
    /// The two outcome weights of `qubit`: two values per grain.
    Weights {
        /// The qubit measured.
        qubit: u64,
    },
    /// The Pauli bilinear form of the masks `x` and `z`: one complex value
    /// (two numbers) per grain.
    Bilinear {
        /// X mask.
        x: u64,
        /// Z mask.
        z: u64,
    },
}

/// Every message of the protocol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    /// Coordinator → worker, first: who is asking.
    Hello {
        /// [`PROTOCOL_VERSION`] of the coordinator.
        protocol: u32,
        /// The session token, hexadecimal.
        token: String,
        /// How often the worker should send a heartbeat while it computes.
        heartbeat_ms: u64,
        /// The coordinator's package version, for the record.
        version: String,
    },
    /// Worker → coordinator: the session is accepted.
    Welcome {
        /// [`PROTOCOL_VERSION`] of the worker.
        protocol: u32,
        /// The worker's package version.
        version: String,
        /// The worker's process id.
        pid: u32,
    },
    /// Worker → coordinator: the session is refused, and why.
    Refused {
        /// The reason.
        reason: Refusal,
    },
    /// Coordinator → worker: the basis and screening of a calculation.
    /// Payload: the threshold, then per shell its centre, exponents and
    /// coefficients.
    Problem {
        /// Identifies the problem in later messages.
        problem: u64,
        /// The basis name, for the record.
        name: String,
        /// Shell structure, in basis order.
        shells: Vec<ShellHeader>,
    },
    /// Worker → coordinator: the problem is prepared.
    Ready {
        /// The problem prepared.
        problem: u64,
        /// The worker's task count.
        tasks: u64,
        /// The worker's handle fingerprint (`Direct::fingerprint`).
        fingerprint: u64,
    },
    /// Coordinator → worker: the densities of one build, row-major, in the
    /// payload.
    Density {
        /// Identifies the build in later messages.
        build: u64,
        /// The problem the build is over.
        problem: u64,
        /// Number of densities.
        densities: u64,
        /// Accumulate `J`.
        coulomb: bool,
        /// Accumulate `K`.
        exchange: bool,
    },
    /// Coordinator → worker: compute tiles `first_tile .. first_tile + tiles`.
    Work {
        /// The build.
        build: u64,
        /// First tile.
        first_tile: u64,
        /// Number of tiles.
        tiles: u64,
        /// Tasks per tile.
        tile_tasks: u64,
    },
    /// Worker → coordinator: the tiles of a [`Message::Work`]; the payload
    /// holds the present tiles' values in tile order.
    Tiles {
        /// The build.
        build: u64,
        /// First tile.
        first_tile: u64,
        /// Per tile, whether any task in it kept a quartet.
        present: Vec<bool>,
    },
    /// Worker → coordinator: a request failed on the worker.
    Failed {
        /// The worker's error.
        message: String,
    },
    /// Worker → coordinator while computing: still alive.
    Heartbeat,
    /// Coordinator → worker: hold shard `rank` of `|0…0⟩` on `qubits` qubits,
    /// sharded by its top `global` qubits. Answered by [`Message::ShardDone`].
    ShardOpen {
        /// Identifies the run in later messages.
        run: u64,
        /// Qubits of the whole register.
        qubits: u64,
        /// Qubits that select the shard.
        global: u64,
        /// This worker's shard.
        rank: u64,
    },
    /// Coordinator → worker: apply these steps in order; none reads another
    /// shard. Kernel values in the payload. Answered by
    /// [`Message::ShardDone`].
    ShardSteps {
        /// The run.
        run: u64,
        /// The steps.
        ops: Vec<ShardOp>,
    },
    /// Coordinator → worker: send the amplitudes on the local indices whose
    /// `controls` bits are set. Answered by [`Message::ShardData`].
    ShardFetch {
        /// The run.
        run: u64,
        /// Local control mask.
        controls: u64,
    },
    /// Coordinator → worker: one side of a step on a sharded qubit. Payload:
    /// the kernel values, then the partner's amplitudes as `ShardFetch`
    /// returned them. Answered by [`Message::ShardData`] with this worker's
    /// amplitudes from before the step when `give_back`, else
    /// [`Message::ShardDone`].
    ShardPair {
        /// The run.
        run: u64,
        /// The step.
        op: ShardOp,
        /// This worker holds the half with the target bit set.
        upper: bool,
        /// Return the amplitudes the partner needs, as they were before.
        give_back: bool,
    },
    /// Coordinator → worker: the grain partials of a reduction. For a
    /// bilinear form whose `x` mask reaches a sharded qubit, the payload is
    /// the whole shard of `partner`. Answered by [`Message::ShardPartials`].
    ShardReduce {
        /// The run.
        run: u64,
        /// What to reduce.
        reduction: ShardReduction,
        /// The rank whose shard the payload holds, if any.
        partner: Option<u64>,
    },
    /// Coordinator → worker: the run is over; free the shard. No reply.
    ShardClose {
        /// The run.
        run: u64,
    },
    /// Worker → coordinator: the request was carried out.
    ShardDone {
        /// The run.
        run: u64,
    },
    /// Worker → coordinator: amplitudes, `(re, im)` pairs in the payload.
    ShardData {
        /// The run.
        run: u64,
    },
    /// Worker → coordinator: grain partials in grain order, in the payload.
    ShardPartials {
        /// The run.
        run: u64,
    },
    /// Coordinator → worker: the orbital and auxiliary bases of a
    /// density-fitted problem, fitted by the worker. Payload: per orbital
    /// shell, then per auxiliary shell, its centre, exponents and
    /// coefficients. Answered by [`Message::Ready`] with the retained
    /// auxiliary count as the task count and the tensor's fingerprint.
    FittedProblem {
        /// Identifies the problem in later messages.
        problem: u64,
        /// The orbital basis name.
        name: String,
        /// Orbital shell structure, in basis order.
        shells: Vec<ShellHeader>,
        /// The auxiliary basis name.
        auxiliary_name: String,
        /// Auxiliary shell structure, in basis order.
        auxiliary_shells: Vec<ShellHeader>,
    },
    /// Coordinator → worker: the inputs of one density-fitted build: the
    /// densities row-major, then the factors of [`FittedExchange::Factors`].
    /// No reply; work requests follow.
    FittedInputs {
        /// Identifies the build in later messages.
        build: u64,
        /// The problem the build is over.
        problem: u64,
        /// Number of densities.
        densities: u64,
        /// Accumulate `J`.
        coulomb: bool,
        /// How `K` is accumulated.
        exchange: FittedExchange,
    },
    /// Coordinator → worker: open a listener for links from the other
    /// workers of `run`, on the interface the coordinator reached this worker
    /// on. Answered by [`Message::ShardPeerAddress`].
    ShardPeerListen {
        /// The run.
        run: u64,
    },
    /// Worker → coordinator: the address its link listener is bound to.
    ShardPeerAddress {
        /// The run.
        run: u64,
        /// `ip:port`.
        address: String,
    },
    /// Coordinator → worker: link with every other rank of the run, the
    /// addresses in rank order. A worker connects to every higher rank and
    /// accepts every lower one, presenting and checking `token`, and accepts
    /// a rank only from the address listed for it. Answered by
    /// [`Message::ShardDone`] when every link is up.
    ShardPeerTable {
        /// The run.
        run: u64,
        /// The run's link token, hexadecimal.
        token: String,
        /// Every rank's link address.
        addresses: Vec<String>,
        /// Longest silence tolerated on a link, in milliseconds.
        silence_ms: u64,
    },
    /// Worker → worker, first on a link: who is connecting.
    PeerHello {
        /// [`PROTOCOL_VERSION`] of the connecting worker.
        protocol: u32,
        /// The run's link token, hexadecimal.
        token: String,
        /// The run.
        run: u64,
        /// The connecting worker's rank.
        rank: u64,
    },
    /// Worker → worker: the link is accepted.
    PeerWelcome {
        /// The run.
        run: u64,
        /// The accepting worker's rank.
        rank: u64,
    },
    /// Worker → worker: the link is refused, and why.
    PeerRefused {
        /// The reason.
        reason: PeerRefusal,
    },
    /// Worker → worker: amplitudes, `(re, im)` pairs in the payload.
    PeerData {
        /// The run.
        run: u64,
    },
    /// Coordinator → worker: this worker's side of a mixing step on a
    /// sharded qubit, its amplitudes exchanged with `partner` over their
    /// link. Kernel values in the payload. Answered by
    /// [`Message::ShardDone`].
    ShardPeerPair {
        /// The run.
        run: u64,
        /// The step.
        op: ShardOp,
        /// The partner's rank.
        partner: u64,
    },
    /// Coordinator → worker: one side of swapping the sharded qubit `global`
    /// (a bit of the rank) with the local qubit `local`: the half of the
    /// shard whose `local` bit differs from this shard's `global` bit is
    /// replaced by the payload. With `give_back`, the half as it was is
    /// returned in [`Message::ShardData`]; else [`Message::ShardDone`].
    ShardSwap {
        /// The run.
        run: u64,
        /// The rank bit.
        global: u64,
        /// The local qubit.
        local: u64,
        /// Return the half that was replaced.
        give_back: bool,
    },
    /// Coordinator → worker: [`Message::ShardSwap`] with the halves
    /// exchanged with `partner` over their link. Answered by
    /// [`Message::ShardDone`].
    ShardPeerSwap {
        /// The run.
        run: u64,
        /// The rank bit.
        global: u64,
        /// The local qubit.
        local: u64,
        /// The partner's rank.
        partner: u64,
    },
    /// Coordinator → worker: [`Message::ShardReduce`] of a bilinear form
    /// whose partner shard is fetched from `partner` over their link (and
    /// this shard sent to it). Answered by [`Message::ShardPartials`].
    ShardPeerReduce {
        /// The run.
        run: u64,
        /// What to reduce.
        reduction: ShardReduction,
        /// The partner's rank.
        partner: u64,
    },
    /// Worker → coordinator: the link to `rank` failed, so that rank is
    /// lost, not this one.
    ShardPeerLost {
        /// The run.
        run: u64,
        /// The partner's rank.
        rank: u64,
        /// What happened.
        reason: String,
    },
    /// Coordinator → worker: copy the shard as the checkpoint of `run` at
    /// instruction `at`, beside the snapshots already held; with `buddy`,
    /// also send the copy to that rank over their link and keep the buddy's.
    /// Answered by [`Message::ShardDone`].
    ShardCheckpoint {
        /// The run.
        run: u64,
        /// The instruction the checkpoint stands before.
        at: u64,
        /// The rank whose snapshot this worker keeps as well.
        buddy: Option<u64>,
    },
    /// Coordinator → worker: keep the payload as rank `rank`'s snapshot of
    /// checkpoint (`run`, `at`). Answered by [`Message::ShardDone`].
    ShardKeep {
        /// The run.
        run: u64,
        /// The instruction the checkpoint stands before.
        at: u64,
        /// The rank the snapshot is of.
        rank: u64,
    },
    /// Coordinator → worker: send rank `rank`'s snapshot of checkpoint
    /// (`run`, `at`). Answered by [`Message::ShardData`] naming `run`.
    ShardSnapshot {
        /// The run the checkpoint was taken in.
        run: u64,
        /// The instruction the checkpoint stands before.
        at: u64,
        /// The rank the snapshot is of.
        rank: u64,
    },
    /// Coordinator → worker: checkpoint (`run`, `at`) is complete; drop
    /// every other snapshot. No reply.
    ShardRelease {
        /// The run.
        run: u64,
        /// The instruction the checkpoint stands before.
        at: u64,
    },
    /// Coordinator → worker: hold shard `rank` of a run resumed from a
    /// checkpoint, its amplitudes in the payload; snapshots are kept.
    /// Answered by [`Message::ShardDone`].
    ShardRestore {
        /// The new run.
        run: u64,
        /// Qubits of the whole register.
        qubits: u64,
        /// Qubits that select the shard.
        global: u64,
        /// This worker's shard.
        rank: u64,
    },
    /// Coordinator → worker: the session is over.
    Bye,
}

/// A message and its payload.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// The message.
    pub message: Message,
    /// Its numbers.
    pub payload: Vec<f64>,
}

/// What can go wrong reading or writing a frame.
#[derive(Debug)]
pub enum WireError {
    /// The peer closed the connection.
    Closed,
    /// Nothing arrived for this long.
    Silent(Duration),
    /// The reader was asked to stop.
    Stopped,
    /// Bytes that are not this protocol.
    Malformed(String),
    /// A socket error.
    Io(std::io::Error),
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Closed => write!(f, "the connection was closed"),
            Self::Silent(d) => write!(f, "no message or heartbeat for {} ms", d.as_millis()),
            Self::Stopped => write!(f, "stopped"),
            Self::Malformed(m) => write!(f, "malformed frame: {m}"),
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}

/// When a reader gives up between slices.
pub struct Watch<'a> {
    /// Longest silence tolerated; `None` waits for ever.
    pub silence: Option<Duration>,
    /// Asked between slices; `true` ends the read with [`WireError::Stopped`].
    pub stop: &'a dyn Fn() -> bool,
}

/// The socket timeout reads are sliced into.
pub const SLICE: Duration = Duration::from_millis(25);

/// Bytes a frame of `message` and `payload` takes on the wire.
#[must_use]
pub fn frame_len(message: &Message, payload: &[f64]) -> u64 {
    let header = serde_json::to_vec(message).map_or(0, |h| h.len());
    (16 + header + 8 * payload.len()) as u64
}

/// Write one frame.
///
/// # Errors
/// The socket's error, or [`WireError::Malformed`] for a header that does not
/// serialize or exceeds [`MAX_HEADER_BYTES`].
pub fn write_frame(
    stream: &mut impl Write,
    message: &Message,
    payload: &[f64],
) -> Result<(), WireError> {
    let header = serde_json::to_vec(message).map_err(|e| WireError::Malformed(e.to_string()))?;
    if header.len() > MAX_HEADER_BYTES {
        return Err(WireError::Malformed(format!(
            "a {} byte header exceeds the {MAX_HEADER_BYTES} byte limit",
            header.len()
        )));
    }
    let header_len =
        u32::try_from(header.len()).map_err(|e| WireError::Malformed(e.to_string()))?;
    let mut bytes = Vec::with_capacity(16 + header.len() + 8 * payload.len());
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    for value in payload {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    stream.write_all(&bytes).map_err(WireError::Io)?;
    stream.flush().map_err(WireError::Io)
}

/// Read one frame from a stream whose read timeout is [`SLICE`].
///
/// # Errors
/// As [`WireError`].
pub fn read_frame(stream: &mut TcpStream, watch: &Watch<'_>) -> Result<Frame, WireError> {
    let mut last = Instant::now();
    let mut head = [0u8; 8];
    fill(stream, &mut head, watch, &mut last)?;
    if head[..4] != MAGIC {
        return Err(WireError::Malformed(
            "the peer does not speak the qemicore-dist protocol (no frame marker)".into(),
        ));
    }
    let header_len = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    if header_len > MAX_HEADER_BYTES {
        return Err(WireError::Malformed(format!(
            "a {header_len} byte header exceeds the {MAX_HEADER_BYTES} byte limit"
        )));
    }
    let mut header = vec![0u8; header_len];
    fill(stream, &mut header, watch, &mut last)?;
    let message: Message =
        serde_json::from_slice(&header).map_err(|e| WireError::Malformed(e.to_string()))?;
    let mut count = [0u8; 8];
    fill(stream, &mut count, watch, &mut last)?;
    let count = u64::from_le_bytes(count);
    if count > MAX_PAYLOAD_VALUES {
        return Err(WireError::Malformed(format!(
            "a payload of {count} values exceeds the {MAX_PAYLOAD_VALUES} value limit"
        )));
    }
    let count = usize::try_from(count).map_err(|e| WireError::Malformed(e.to_string()))?;
    let mut raw = vec![0u8; 8 * count];
    fill(stream, &mut raw, watch, &mut last)?;
    let payload = raw
        .chunks_exact(8)
        .map(|b| {
            f64::from_bits(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        })
        .collect();
    Ok(Frame { message, payload })
}

/// Fill `buf`, resuming across socket timeouts.
fn fill(
    stream: &mut TcpStream,
    buf: &mut [u8],
    watch: &Watch<'_>,
    last: &mut Instant,
) -> Result<(), WireError> {
    let mut filled = 0;
    while filled < buf.len() {
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Err(WireError::Closed),
            Ok(k) => {
                filled += k;
                *last = Instant::now();
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if (watch.stop)() {
                    return Err(WireError::Stopped);
                }
                if let Some(silence) = watch.silence
                    && last.elapsed() > silence
                {
                    return Err(WireError::Silent(silence));
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::BrokenPipe
                        | ErrorKind::UnexpectedEof
                ) =>
            {
                return Err(WireError::Closed);
            }
            Err(e) => return Err(WireError::Io(e)),
        }
    }
    Ok(())
}

/// A basis as a [`Message::Problem`] header and payload, with the threshold
/// first in the payload.
#[must_use]
pub fn encode_basis(problem: u64, basis: &BasisSet, threshold: f64) -> (Message, Vec<f64>) {
    let mut payload = vec![threshold];
    let shells = encode_shells(basis, &mut payload);
    (
        Message::Problem {
            problem,
            name: basis.name.clone(),
            shells,
        },
        payload,
    )
}

/// The orbital and auxiliary bases as a [`Message::FittedProblem`].
#[must_use]
pub fn encode_fitted(problem: u64, basis: &BasisSet, auxiliary: &BasisSet) -> (Message, Vec<f64>) {
    let mut payload = Vec::new();
    let shells = encode_shells(basis, &mut payload);
    let auxiliary_shells = encode_shells(auxiliary, &mut payload);
    (
        Message::FittedProblem {
            problem,
            name: basis.name.clone(),
            shells,
            auxiliary_name: auxiliary.name.clone(),
            auxiliary_shells,
        },
        payload,
    )
}

fn encode_shells(basis: &BasisSet, payload: &mut Vec<f64>) -> Vec<ShellHeader> {
    basis
        .shells
        .iter()
        .map(|shell| {
            payload.extend([shell.center.x, shell.center.y, shell.center.z]);
            payload.extend_from_slice(&shell.exponents);
            payload.extend_from_slice(&shell.coefficients);
            ShellHeader {
                l: shell.l,
                atom: shell.atom as u64,
                pure: shell.pure,
                primitives: shell.exponents.len() as u64,
            }
        })
        .collect()
}

/// The basis and threshold of a [`Message::Problem`], bit for bit as encoded.
///
/// # Errors
/// [`WireError::Malformed`] when the payload does not match the headers.
pub fn decode_basis(
    name: &str,
    shells: &[ShellHeader],
    payload: &[f64],
) -> Result<(BasisSet, f64), WireError> {
    let short = || WireError::Malformed("the basis payload is shorter than its shells".into());
    let (&threshold, mut rest) = payload.split_first().ok_or_else(short)?;
    let basis = decode_shells(name, shells, &mut rest)?;
    if !rest.is_empty() {
        return Err(WireError::Malformed(
            "the basis payload is longer than its shells".into(),
        ));
    }
    Ok((basis, threshold))
}

/// The orbital and auxiliary bases of a [`Message::FittedProblem`], bit for
/// bit as encoded.
///
/// # Errors
/// [`WireError::Malformed`] when the payload does not match the headers.
pub fn decode_fitted(
    (name, shells): (&str, &[ShellHeader]),
    (auxiliary_name, auxiliary_shells): (&str, &[ShellHeader]),
    payload: &[f64],
) -> Result<(BasisSet, BasisSet), WireError> {
    let mut rest = payload;
    let basis = decode_shells(name, shells, &mut rest)?;
    let auxiliary = decode_shells(auxiliary_name, auxiliary_shells, &mut rest)?;
    if !rest.is_empty() {
        return Err(WireError::Malformed(
            "the basis payload is longer than its shells".into(),
        ));
    }
    Ok((basis, auxiliary))
}

fn decode_shells(
    name: &str,
    shells: &[ShellHeader],
    rest: &mut &[f64],
) -> Result<BasisSet, WireError> {
    let short = || WireError::Malformed("the basis payload is shorter than its shells".into());
    let mut out = Vec::with_capacity(shells.len());
    for header in shells {
        let primitives =
            usize::try_from(header.primitives).map_err(|e| WireError::Malformed(e.to_string()))?;
        let need = 3 + 2 * primitives;
        if rest.len() < need || primitives == 0 {
            return Err(short());
        }
        let (this, tail) = rest.split_at(need);
        *rest = tail;
        out.push(Shell {
            l: header.l,
            exponents: this[3..3 + primitives].to_vec(),
            coefficients: this[3 + primitives..].to_vec(),
            center: Point {
                x: this[0],
                y: this[1],
                z: this[2],
            },
            atom: usize::try_from(header.atom).map_err(|e| WireError::Malformed(e.to_string()))?,
            pure: header.pure,
        });
    }
    Ok(BasisSet {
        shells: out,
        name: name.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Molecule};

    #[test]
    fn a_basis_crosses_the_wire_bit_for_bit() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let (message, payload) = encode_basis(7, &basis, 1e-12);
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &message, &payload).expect("write");
        // Through a real socket, so the sliced reader is what is tested.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let sender = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            s.write_all(&bytes).expect("send");
        });
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_read_timeout(Some(SLICE)).expect("timeout");
        let frame = read_frame(
            &mut stream,
            &Watch {
                silence: Some(Duration::from_secs(5)),
                stop: &|| false,
            },
        )
        .expect("read");
        sender.join().expect("sender");
        let Message::Problem {
            problem,
            name,
            shells,
        } = frame.message
        else {
            panic!("not a problem: {:?}", frame.message);
        };
        assert_eq!(problem, 7);
        let (back, threshold) = decode_basis(&name, &shells, &frame.payload).expect("decode");
        assert_eq!(threshold.to_bits(), 1e-12_f64.to_bits());
        assert_eq!(back.shells, basis.shells);
        for (a, b) in back.shells.iter().zip(&basis.shells) {
            for (x, y) in a.exponents.iter().zip(&b.exponents) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
        assert!(decode_basis(&name, &shells, &frame.payload[..10]).is_err());
    }

    #[test]
    fn a_stream_without_the_marker_is_not_this_protocol() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let sender = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            s.write_all(b"GET / HTTP/1.1\r\n\r\n").expect("send");
        });
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_read_timeout(Some(SLICE)).expect("timeout");
        let err = read_frame(
            &mut stream,
            &Watch {
                silence: Some(Duration::from_secs(5)),
                stop: &|| false,
            },
        )
        .expect_err("not ours");
        sender.join().expect("sender");
        assert!(matches!(err, WireError::Malformed(m) if m.contains("does not speak")));
    }
}
