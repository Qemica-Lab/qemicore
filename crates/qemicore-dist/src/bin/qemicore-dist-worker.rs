//! A qemicore-dist worker process.
//!
//! ```text
//! qemicore-dist-worker [--listen ADDR] [--abandon-after N | --stall-after N]
//! ```
//!
//! The session token is read from the environment variable
//! `QEMICORE_DIST_TOKEN` (64 hexadecimal digits), not from the command line,
//! so it does not show in a process listing. `--listen` defaults to
//! `127.0.0.1:0`; the address actually bound is printed on the first line of
//! standard output as `listening on ADDR`. Listening on a routable address
//! exposes the worker to anyone who can reach it and knows the token, which
//! travels in clear text (`qemicore_dist::token`).
//!
//! `--abandon-after` and `--stall-after` inject a failure after `N` work
//! requests — the process exits with status 3, or stops answering — for
//! testing a coordinator's recovery.

use std::io::Write;
use std::net::TcpListener;
use std::process::ExitCode;

use qemicore_common::ctx::Ctx;
use qemicore_dist::{Fault, SessionToken, WorkerOptions, serve};

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("qemicore-dist-worker: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut listen = "127.0.0.1:0".to_string();
    let mut fault = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match arg.as_str() {
            "--listen" => listen = value("--listen")?,
            "--abandon-after" => {
                let after = value("--abandon-after")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                fault = Some(Fault::Abandon { after });
            }
            "--stall-after" => {
                let after = value("--stall-after")?
                    .parse()
                    .map_err(|e| format!("{e}"))?;
                fault = Some(Fault::Stall { after });
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let token = std::env::var("QEMICORE_DIST_TOKEN")
        .map_err(|_| "QEMICORE_DIST_TOKEN is not set".to_string())?;
    let token = SessionToken::from_hex(&token).map_err(|e| e.to_string())?;
    let listener = TcpListener::bind(&listen).map_err(|e| format!("binding {listen}: {e}"))?;
    let address = listener.local_addr().map_err(|e| e.to_string())?;
    {
        let mut out = std::io::stdout().lock();
        writeln!(out, "listening on {address}").map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    let options = WorkerOptions { token, fault };
    match serve(&listener, &options, &Ctx::new()) {
        // Only an injected abandonment ends `serve` successfully: die as a
        // crashed node would, without a goodbye.
        Ok(()) => Ok(ExitCode::from(3)),
        Err(e) => Err(e.to_string()),
    }
}
