//! `qemicore serve --http ADDR`: the served interface over localhost HTTP,
//! in the shape of MCP's Streamable HTTP transport (revision 2025-03-26 and
//! later): one endpoint, `/mcp`, a JSON-RPC message POSTed in each request
//! and its response returned as the body, `application/json`.
//!
//! The tools, the guardrails, the session ceilings, the rate limits and the
//! store are the stdio server's (`crate::serve`), because they are
//! `qemicore_workflow::surface`'s; this file is a second transport, built on
//! `std::net` alone.
//!
//! # Who may connect
//!
//! - **Loopback by default.** The listener binds to the address given and
//!   refuses one that is not a loopback address unless `--allow-remote` is
//!   also given, which prints a warning: the protocol is plain HTTP, and a
//!   bearer token on an open network is readable by anyone on the path.
//! - **A bearer token on every request.** Read from `QEMICORE_SERVE_TOKEN`,
//!   or generated from `/dev/urandom` and printed on stderr at start. A
//!   request without `Authorization: Bearer <token>`, or with another token,
//!   is answered `401` and nothing else is read from it. Tokens are compared
//!   in time independent of where they differ.
//! - **No cross-origin pages.** A request carrying an `Origin` header that
//!   is not a loopback origin is answered `403`, so a web page the user
//!   visits cannot drive the engine through the browser (DNS rebinding).
//!
//! # Sessions
//!
//! An `initialize` request without an `Mcp-Session-Id` opens a session: one
//! guardrail [`Session`](qemicore::workflow::guardrails::Session) of the
//! configured ceilings, answered with its id in the `Mcp-Session-Id`
//! header, which every later request of that client carries. Each client's
//! ceilings and counters are its own; the store file is shared. A request
//! naming an unknown session is answered `404`, one with none `400`;
//! `DELETE /mcp` ends a session.
//!
//! # Jobs
//!
//! A request is served on its connection's thread. Every call is admitted
//! against its session's rate and concurrency ceilings when it arrives; a
//! job (`run`, `graph`, `quantum`) then runs one at a time across the whole
//! server, as on stdio, so two clients' jobs queue rather than share the
//! machine's memory. A `notifications/cancelled` POSTed by the client that
//! sent a request cancels it through its context, and the request is
//! answered with its `CANCELLED` document.
//!
//! # What is not here
//!
//! - **Server-sent events.** `GET /mcp` is answered `405`: there is no
//!   stream, so progress notifications go to stderr as on a stdio run with
//!   no progress token, and the server sends no requests of its own.
//! - **TLS.** Plain HTTP; put a reverse proxy in front of a remote listener.
//! - **Chunked request bodies.** A body needs a `Content-Length`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use qemicore::common::QError;
use qemicore::common::ctx::{Ctx, ProgressSink};
use qemicore::workflow::guardrails::{Limits, SystemClock};
use qemicore::workflow::surface::{Answer, Call, Surface, error_response};
use serde_json::{Value, json};

use crate::JsonlProgress;

/// The environment variable the bearer token is read from.
pub(crate) const TOKEN_VARIABLE: &str = "QEMICORE_SERVE_TOKEN";

/// Shortest token accepted from the environment, in characters.
const MIN_TOKEN_CHARS: usize = 16;

/// Largest request body, bytes: a quantum request at its ceiling, escaped.
const MAX_BODY_BYTES: usize = qemicore::workflow::quantum::MAX_REQUEST_BYTES + (1 << 20);

/// Largest request head (request line and headers), bytes.
const MAX_HEAD_BYTES: usize = 64 << 10;

/// Connections served at once; one more is answered `503`.
const MAX_CONNECTIONS: usize = 64;

/// Sessions held at once; an `initialize` past it is answered `503`.
const MAX_SESSIONS: usize = 256;

/// An idle connection is closed after this long.
const IDLE: Duration = Duration::from_mins(5);

/// Stack of a connection's thread: a job runs on it (see `crate::serve`).
const STACK_BYTES: usize = 64 << 20;

/// What `serve --http` was asked for.
#[derive(Debug, Clone)]
pub(crate) struct HttpOptions {
    /// The address to bind, as given.
    pub(crate) address: String,
    /// Whether a non-loopback address is allowed.
    pub(crate) allow_remote: bool,
}

/// The server's shared state.
struct Server {
    token: String,
    limits: Limits,
    store: Option<PathBuf>,
    commands: Value,
    /// The provider registry every session resolves through.
    registry: Arc<dyn qemicore::workflow::providers::Registry>,
    sessions: Mutex<HashMap<String, Surface>>,
    /// Requests running, by session and request id: their contexts, for
    /// cancellation.
    running: Mutex<HashMap<(String, String), Ctx>>,
    /// One job at a time across the server.
    jobs: Mutex<()>,
    connections: AtomicUsize,
}

fn argv(message: String) -> QError {
    QError::InvalidInput {
        field: "--http".into(),
        message,
    }
}

/// The address to listen on, refused when it is not loopback and remote
/// clients were not allowed.
///
/// # Errors
/// [`QError::InvalidInput`] for an address that does not resolve, or a
/// non-loopback one without `--allow-remote`.
pub(crate) fn bind_address(options: &HttpOptions) -> Result<SocketAddr, QError> {
    let addresses: Vec<SocketAddr> = options
        .address
        .to_socket_addrs()
        .map_err(|e| argv(format!("{}: {e}", options.address)))?
        .collect();
    let first = *addresses
        .first()
        .ok_or_else(|| argv(format!("{} resolves to no address", options.address)))?;
    if !addresses.iter().all(|a| a.ip().is_loopback()) && !options.allow_remote {
        return Err(argv(format!(
            "{} is not a loopback address; the served interface listens on 127.0.0.1 or ::1 \
             unless --allow-remote is given",
            options.address
        )));
    }
    Ok(first)
}

/// The bearer token: the environment's, or a fresh one.
fn token() -> Result<(String, bool), QError> {
    if let Ok(given) = std::env::var(TOKEN_VARIABLE) {
        let given = given.trim().to_owned();
        if given.chars().count() < MIN_TOKEN_CHARS || !given.chars().all(|c| c.is_ascii_graphic()) {
            return Err(QError::InvalidInput {
                field: TOKEN_VARIABLE.into(),
                message: format!(
                    "the token must be at least {MIN_TOKEN_CHARS} printable characters with no \
                     spaces"
                ),
            });
        }
        return Ok((given, false));
    }
    Ok((random_hex(32)?, true))
}

/// `bytes` bytes of `/dev/urandom`, as hex.
fn random_hex(bytes: usize) -> Result<String, QError> {
    let path = "/dev/urandom";
    let mut buffer = vec![0_u8; bytes];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut buffer))
        .map_err(|e| QError::Unsupported {
            what: format!("a random token from {path} ({e})"),
            hint: Some(format!("set {TOKEN_VARIABLE} to a token of your own")),
        })?;
    Ok(buffer.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    }))
}

/// Equality that takes the same time wherever two strings differ.
fn same_secret(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut differ = a.len() ^ b.len();
    for (i, x) in a.iter().enumerate() {
        differ |= usize::from(x ^ b.get(i % b.len().max(1)).copied().unwrap_or(0));
    }
    differ == 0
}

/// Serve until killed.
pub(crate) fn serve(
    options: &HttpOptions,
    limits: Limits,
    store: Option<PathBuf>,
    commands: Value,
    registry: Arc<dyn qemicore::workflow::providers::Registry>,
) -> std::process::ExitCode {
    let address = match bind_address(options) {
        Ok(address) => address,
        Err(error) => return crate::exit_for(&error),
    };
    if !address.ip().is_loopback() {
        eprintln!(
            "qemicore serve: WARNING: listening on {address}, which is not a loopback address. \
             Plain HTTP: the bearer token and every document cross the network unencrypted, and \
             anyone holding the token runs jobs on this machine."
        );
    }
    let (token, generated) = match token() {
        Ok(token) => token,
        Err(error) => return crate::exit_for(&error),
    };
    // A surface built once to check the ceilings and report them.
    if let Err(error) = Surface::new(limits.clone(), Arc::new(SystemClock::new()), store.clone()) {
        return crate::exit_for(&error);
    }
    let listener = match TcpListener::bind(address) {
        Ok(listener) => listener,
        Err(error) => return crate::exit_for(&QError::io(address.to_string(), &error)),
    };
    let bound = listener.local_addr().unwrap_or(address);
    eprintln!("qemicore serve: MCP over HTTP at http://{bound}/mcp");
    if generated {
        eprintln!("qemicore serve: bearer token: {token}");
    } else {
        eprintln!("qemicore serve: bearer token from {TOKEN_VARIABLE}");
    }
    let server = Arc::new(Server {
        token,
        limits,
        store,
        commands,
        registry,
        sessions: Mutex::new(HashMap::new()),
        running: Mutex::new(HashMap::new()),
        jobs: Mutex::new(()),
        connections: AtomicUsize::new(0),
    });
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if server.connections.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
            server.connections.fetch_sub(1, Ordering::AcqRel);
            let mut stream = stream;
            let _ = respond(
                &mut stream,
                503,
                &[],
                &json!({"error": "too many connections"}),
            );
            continue;
        }
        let server = Arc::clone(&server);
        let spawned = std::thread::Builder::new()
            .name("qemicore-serve-http".into())
            .stack_size(STACK_BYTES)
            .spawn(move || {
                connection(&server, stream);
                server.connections.fetch_sub(1, Ordering::AcqRel);
            });
        if spawned.is_err() {
            eprintln!("qemicore serve: cannot start a connection's thread");
        }
    }
    std::process::ExitCode::SUCCESS
}

/// One HTTP request.
struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn closes(&self) -> bool {
        self.header("connection")
            .is_some_and(|v| v.eq_ignore_ascii_case("close"))
    }
}

/// What reading a request ended in.
enum Incoming {
    Request(Request),
    /// The peer closed the connection between requests.
    Closed,
    /// A malformed request, answered with this status and closed.
    Bad(u16, &'static str),
}

fn read_request(reader: &mut BufReader<TcpStream>) -> Incoming {
    let mut head = 0_usize;
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) | Err(_) => return Incoming::Closed,
        Ok(n) => head += n,
    }
    let mut parts = line.split_whitespace();
    let (Some(method), Some(path), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        return Incoming::Bad(400, "malformed request line");
    };
    if !version.starts_with("HTTP/1.") {
        return Incoming::Bad(505, "HTTP/1.x only");
    }
    let (method, path) = (method.to_owned(), path.to_owned());
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return Incoming::Bad(400, "the headers end early"),
            Ok(n) => head += n,
        }
        if head > MAX_HEAD_BYTES {
            return Incoming::Bad(431, "request headers too large");
        }
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Incoming::Bad(400, "malformed header");
        };
        headers.push((name.trim().to_owned(), value.trim().to_owned()));
    }
    let mut request = Request {
        method,
        path,
        headers,
        body: Vec::new(),
    };
    if request
        .header("transfer-encoding")
        .is_some_and(|v| !v.eq_ignore_ascii_case("identity"))
    {
        return Incoming::Bad(411, "a body needs a Content-Length");
    }
    let length = match request.header("content-length") {
        None => 0,
        Some(value) => match value.parse::<usize>() {
            Ok(n) if n <= MAX_BODY_BYTES => n,
            Ok(_) => return Incoming::Bad(413, "request body too large"),
            Err(_) => return Incoming::Bad(400, "malformed Content-Length"),
        },
    };
    request.body = vec![0; length];
    if reader.read_exact(&mut request.body).is_err() {
        return Incoming::Bad(400, "the body ends early");
    }
    Incoming::Request(request)
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

fn respond(
    stream: &mut TcpStream,
    status: u16,
    headers: &[(&str, &str)],
    body: &Value,
) -> std::io::Result<()> {
    let text = if status == 202 {
        String::new()
    } else {
        body.to_string()
    };
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\n",
        reason(status),
        text.len()
    );
    for (name, value) in headers {
        let _ = write!(head, "{name}: {value}\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(text.as_bytes())?;
    stream.flush()
}

/// Whether an `Origin` header names this machine.
fn loopback_origin(origin: &str) -> bool {
    let host = origin
        .split("://")
        .nth(1)
        .unwrap_or(origin)
        .split('/')
        .next()
        .unwrap_or("");
    let host = host
        .rsplit_once(':')
        .filter(|(_, port)| port.chars().all(|c| c.is_ascii_digit()))
        .map_or(host, |(h, _)| h);
    matches!(host, "localhost" | "127.0.0.1" | "[::1]" | "::1") || host.starts_with("127.")
}

fn connection(server: &Server, stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(IDLE));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    loop {
        let request = match read_request(&mut reader) {
            Incoming::Request(request) => request,
            Incoming::Closed => return,
            Incoming::Bad(status, why) => {
                let _ = respond(
                    &mut writer,
                    status,
                    &[("Connection", "close")],
                    &json!({"error": why}),
                );
                return;
            }
        };
        let close = request.closes();
        let (status, headers, body) = handle(server, &request);
        let mut headers: Vec<(&str, &str)> =
            headers.iter().map(|(n, v)| (*n, v.as_str())).collect();
        if close {
            headers.push(("Connection", "close"));
        }
        if status == 401 {
            headers.push(("WWW-Authenticate", "Bearer"));
        }
        if respond(&mut writer, status, &headers, &body).is_err() || close {
            return;
        }
    }
}

type Reply = (u16, Vec<(&'static str, String)>, Value);

fn plain(status: u16, error: &str) -> Reply {
    (status, Vec::new(), json!({"error": error}))
}

fn handle(server: &Server, request: &Request) -> Reply {
    if let Some(origin) = request.header("origin")
        && !loopback_origin(origin)
    {
        return plain(403, "cross-origin requests are refused");
    }
    let authorized = request
        .header("authorization")
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|given| same_secret(given.trim(), &server.token));
    if !authorized {
        return plain(
            401,
            "a bearer token is required: Authorization: Bearer <token>",
        );
    }
    let path = request.path.split('?').next().unwrap_or("");
    if path != "/mcp" && path != "/" {
        return plain(404, "the endpoint is /mcp");
    }
    let session = request.header("mcp-session-id").map(str::to_owned);
    match request.method.as_str() {
        "POST" => post(server, request, session),
        "DELETE" => match session {
            Some(id) => {
                let removed = server
                    .sessions
                    .lock()
                    .is_ok_and(|mut s| s.remove(&id).is_some());
                if removed {
                    (200, Vec::new(), json!({}))
                } else {
                    plain(404, "no such session")
                }
            }
            None => plain(400, "DELETE needs an Mcp-Session-Id"),
        },
        "GET" => plain(
            405,
            "this server opens no event stream; POST JSON-RPC messages to /mcp",
        ),
        _ => plain(405, "POST, or DELETE to end a session"),
    }
}

fn surface(server: &Server) -> Result<Surface, QError> {
    Ok(Surface::new(
        server.limits.clone(),
        Arc::new(SystemClock::new()),
        server.store.clone(),
    )?
    .with_commands(server.commands.clone())
    .with_registry(Arc::clone(&server.registry)))
}

fn post(server: &Server, request: &Request, session: Option<String>) -> Reply {
    if request
        .header("content-type")
        .is_some_and(|t| !t.to_ascii_lowercase().starts_with("application/json"))
    {
        return plain(415, "the body is a JSON-RPC message, application/json");
    }
    let message: Value = match serde_json::from_slice(&request.body) {
        Ok(message) => message,
        Err(error) => {
            return (
                400,
                Vec::new(),
                error_response(&Value::Null, -32700, &format!("parse error: {error}")),
            );
        }
    };
    if message.is_array() {
        return (
            400,
            Vec::new(),
            error_response(&Value::Null, -32600, "one JSON-RPC message per request"),
        );
    }
    let method = message
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    // A new session: `initialize`, without an id.
    let (id, surface) = match session {
        None if method == "initialize" => {
            let surface = match surface(server) {
                Ok(surface) => surface,
                Err(error) => return plain(503, &error.to_string()),
            };
            let Ok(id) = random_hex(16) else {
                return plain(503, "no session id could be generated");
            };
            let Ok(mut sessions) = server.sessions.lock() else {
                return plain(503, "the session table is unavailable");
            };
            if sessions.len() >= MAX_SESSIONS {
                return plain(503, "too many sessions; DELETE one");
            }
            sessions.insert(id.clone(), surface.clone());
            (id, surface)
        }
        None => return plain(400, "an Mcp-Session-Id is required; send initialize first"),
        Some(id) => {
            let found = server
                .sessions
                .lock()
                .ok()
                .and_then(|s| s.get(&id).cloned());
            match found {
                Some(surface) => (id, surface),
                None => return plain(404, "no such session; initialize again"),
            }
        }
    };
    let headers = vec![("Mcp-Session-Id", id.clone())];
    let Some(request_id) = message.get("id").cloned() else {
        // A notification: a cancellation reaches the running request it
        // names; every other is accepted and has no answer.
        if method == "notifications/cancelled"
            && let Some(target) = message.get("params").and_then(|p| p.get("requestId"))
            && let Ok(running) = server.running.lock()
            && let Some(ctx) = running.get(&(id.clone(), target.to_string()))
        {
            ctx.cancel_token().cancel();
        }
        return (202, headers, Value::Null);
    };
    let response = if method == "tools/call" {
        tool_call(server, &surface, &id, &request_id, &message)
    } else {
        surface.handle(&message).unwrap_or(Value::Null)
    };
    (200, headers, response)
}

fn tool_call(
    server: &Server,
    surface: &Surface,
    session: &str,
    request_id: &Value,
    message: &Value,
) -> Value {
    let tool =
        |answer: &Answer| json!({"jsonrpc": "2.0", "id": request_id, "result": answer.content()});
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return error_response(request_id, -32602, "tools/call needs a name");
    };
    let arguments = params.get("arguments").cloned().unwrap_or(json!({}));
    let permit = match surface.admit() {
        Ok(permit) => permit,
        Err(refusal) => return tool(&refusal),
    };
    let answer = match surface.call(name, &arguments) {
        Err((code, text)) => return error_response(request_id, code, &text),
        Ok(Call::Answer(answer)) => answer,
        Ok(Call::Run(run)) => {
            let sink: Arc<dyn ProgressSink> = Arc::new(JsonlProgress { detail: false });
            let ctx = run.context().with_progress(sink);
            let key = (session.to_owned(), request_id.to_string());
            if let Ok(mut running) = server.running.lock() {
                running.insert(key.clone(), ctx.clone());
            }
            let answer = {
                // One job at a time across the server, as on stdio.
                let _turn = server
                    .jobs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let failure = run.failure();
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run.execute(&ctx)))
                    .unwrap_or_else(|_| {
                        failure.answer(
                            &ctx,
                            QError::Internal {
                                location: "serve::http".into(),
                                message: "the job panicked".into(),
                            },
                        )
                    })
            };
            if let Ok(mut running) = server.running.lock() {
                running.remove(&key);
            }
            answer
        }
    };
    drop(permit);
    tool(&answer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loopback_binds_without_allow_remote() {
        let local = HttpOptions {
            address: "127.0.0.1:0".into(),
            allow_remote: false,
        };
        assert!(bind_address(&local).is_ok());
        let remote = HttpOptions {
            address: "0.0.0.0:0".into(),
            allow_remote: false,
        };
        let error = bind_address(&remote).unwrap_err();
        assert!(error.to_string().contains("--allow-remote"), "{error}");
        let allowed = HttpOptions {
            allow_remote: true,
            ..remote
        };
        assert!(bind_address(&allowed).is_ok());
    }

    #[test]
    fn secrets_compare_whole_and_origins_by_host() {
        assert!(same_secret("abcdef0123456789", "abcdef0123456789"));
        assert!(!same_secret("abcdef0123456789", "abcdef012345678"));
        assert!(!same_secret("abcdef0123456789", "abcdef0123456780"));
        assert!(!same_secret("", "x"));
        for ok in [
            "http://localhost:8080",
            "http://127.0.0.1",
            "http://[::1]:3000",
        ] {
            assert!(loopback_origin(ok), "{ok}");
        }
        for bad in [
            "https://evil.example",
            "http://localhost.evil.example:80",
            "null",
        ] {
            assert!(!loopback_origin(bad), "{bad}");
        }
    }
}
