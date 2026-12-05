//! One Hartree–Fock energy with its Fock builds spread over worker
//! processes: the job layer of [`qemicore_dist`].
//!
//! # What runs
//!
//! `engine.workers = ["host:port", ...]` on a job with `method.method =
//! "RHF"` or `"UHF"` (or `"HF"`, closed or open shell), `engine.fock =
//! "direct"` or `"df"` and `task.prop = "energy"`: every Coulomb and
//! exchange build of the SCF — iterations, Newton steps and the stability
//! analysis alike — is cut into tiles and computed by the workers. The
//! integral-direct build is tiled by its shell-pair task list
//! ([`qemicore_dist::run_rhf`], [`qemicore_dist::run_uhf`], the α and β
//! builds of a UHF iteration one paired pass); the density-fitted one by
//! auxiliary function ([`qemicore_dist::DistributedDf`] with
//! [`qemicore_dist::df::run_rhf`] and [`qemicore_dist::df::run_uhf`], every
//! worker fitting the same tensor over the job's auxiliary basis). The
//! workers are `qemicore worker --listen ADDR` processes started with the
//! same session token, which both sides read from `QEMICORE_DIST_TOKEN`
//! ([`set_session_token`] for a caller in the same process). The converged
//! state is an ordinary reference — for the fitted build with the native
//! fit's record and budget term restored — so the default populations and
//! the result block are the native route's.
//!
//! # Identity
//!
//! The worker list and the timeouts change when the energy arrives and never
//! its bits — at one task per tile the distributed build is the in-process
//! direct (or fitted) build to the bit, for any number of workers and with
//! workers lost mid-build — so neither is in the canonical document and the
//! run id is the job's without them. `engine.tile_tasks` above one reassociates the
//! sums: the bits are then the same for any worker count but not the
//! in-process ones, so a longer tile is written back and hashed (and runs
//! through the coordinator even with no worker named), and one task per tile
//! is written back as absence. Who computed what is recorded under
//! `run.distributed`, beside the wall time, outside the cache audit's
//! comparison.
//!
//! # What is refused
//!
//! By name, in `validate_request`: any of the three controls on another
//! method (ROHF among them), a functional, the dense Fock build, another
//! property, a cell or another Hamiltonian, an accuracy target, a basis-set
//! ladder, and the analyses and exports of the reference beyond its energy
//! and default populations; timeouts without workers; a malformed or
//! repeated address. DFT grids, correlated methods and ROHF are not in
//! [`qemicore_dist`] at all.

use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Mutex;
use std::time::Duration;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::distributed::{DistributedRunInfo, WorkerTiles};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};
use qemicore_dist::{
    Cluster, DistributedDf, DistributedJk, Ledger, Session, SessionToken, Tiling, Timeouts,
};
use qemicore_ints::{IntegralEngine, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::{FITTING_ERROR_PER_ATOM, FittingInfo, FockBuild};
use qemicore_scf::provider::Consumer;
use qemicore_scf::rhf::RhfResult;
use qemicore_scf::uhf::UhfResult;

/// The environment variable the session token is read from, on both sides.
pub const TOKEN_VARIABLE: &str = "QEMICORE_DIST_TOKEN";

/// A token set by a caller in this process; read before the environment.
static TOKEN: Mutex<Option<SessionToken>> = Mutex::new(None);

/// Set (or clear) the session token distributed jobs in this process
/// connect with, in place of `QEMICORE_DIST_TOKEN`. For a caller that starts
/// its workers itself — a test, an embedding application — and so holds the
/// token already.
pub fn set_session_token(token: Option<SessionToken>) {
    if let Ok(mut slot) = TOKEN.lock() {
        *slot = token;
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// A distributed request, resolved: what [`run_rhf`] needs, and where it
/// leaves the record of who computed what.
#[derive(Debug)]
pub(crate) struct Request {
    /// The addresses as the job wrote them.
    workers: Vec<String>,
    /// Tasks per tile.
    tiling: Tiling,
    /// Waiting limits.
    timeouts: Timeouts,
    /// The ledger of the last run, for `run.distributed`.
    record: Mutex<Option<DistributedRunInfo>>,
}

impl Request {
    /// The record of the run, taken once.
    pub(crate) fn take_record(&self) -> Option<DistributedRunInfo> {
        self.record.lock().ok().and_then(|mut slot| slot.take())
    }

    /// The tile length to write back: `Some` only above one.
    fn identity_tile(&self) -> Option<u32> {
        (self.tiling.tile_tasks > 1)
            .then(|| u32::try_from(self.tiling.tile_tasks).unwrap_or(u32::MAX))
    }
}

/// Whether the job names any of the three controls.
pub(crate) fn named(spec: &JobSpec) -> bool {
    let engine = &spec.engine;
    !engine.workers.is_empty() || engine.tile_tasks.is_some() || engine.worker_timeouts.is_some()
}

/// The subject of a refusal.
fn subject(spec: &JobSpec) -> String {
    if spec.engine.workers.is_empty() {
        "engine.tile_tasks (a distributed Fock build)".into()
    } else {
        format!(
            "distributed Fock builds (engine.workers, {} worker(s))",
            spec.engine.workers.len()
        )
    }
}

/// The door: every request carrying one of the controls, refused by name
/// for everything the distributed build does not run.
///
/// # Errors
/// [`QError::Unsupported`] naming the controls and what they cannot be
/// combined with; [`QError::InvalidInput`] naming the field for a malformed
/// or repeated address, a zero tile, timeouts without workers or a
/// non-positive timeout.
#[allow(
    clippy::too_many_lines,
    reason = "the door, one refusal per family of request"
)]
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !named(spec) {
        return Ok(());
    }
    controls(spec)?;
    let subject = subject(spec);
    let hint = "a distributed Fock build is offered for a Hartree-Fock energy of an isolated \
        molecule on the integral-direct or density-fitted build: method.method = \"RHF\", \
        \"UHF\" or \"HF\", engine.fock = \"direct\" or \"df\", task.prop = \"energy\". Drop \
        engine.workers, engine.tile_tasks and engine.worker_timeouts to run the job in process";
    let method = spec.method.method.to_ascii_uppercase();
    if !matches!(method.as_str(), "RHF" | "HF" | "UHF") {
        return Err(refuse(
            format!(
                "{subject} with method.method = {:?}{}",
                spec.method.method,
                if method == "ROHF" {
                    ": the distributed build has no ROHF entry point"
                } else {
                    ""
                }
            ),
            hint,
        ));
    }
    if !spec.method.functional.is_empty() || spec.method.xc.is_some() {
        return Err(refuse(
            format!(
                "{subject} with a functional ({}): no exchange-correlation grid is distributed",
                if spec.method.functional.is_empty() {
                    "method.xc"
                } else {
                    spec.method.functional.as_str()
                }
            ),
            hint,
        ));
    }
    if !matches!(spec.engine.fock.as_deref(), Some("direct" | "df")) {
        return Err(refuse(
            format!(
                "{subject} with engine.fock {}: the tiles are the integral-direct build's task \
                 list or the density-fitted build's auxiliary functions",
                spec.engine
                    .fock
                    .as_deref()
                    .map_or_else(|| "unset".to_owned(), |name| format!("= {name:?}"))
            ),
            "set engine.fock = \"direct\" (or \"df\" for the fitted build)",
        ));
    }
    if spec.task.prop != "energy" {
        return Err(refuse(
            format!("task.prop = {:?} with {subject}", spec.task.prop),
            hint,
        ));
    }
    let other = if spec.cell.is_some() {
        Some("a periodic cell")
    } else if !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
    {
        Some("a solvent model")
    } else if spec.embedding.is_some() {
        Some("external point charges (embedding)")
    } else if spec.fragmentation.is_some() {
        Some("a fragmentation block")
    } else if spec.method.ecp.is_some() || spec.method.nuclei.is_some() {
        Some("an effective core potential or a nuclear model")
    } else if crate::x2c::requested(spec) || crate::ecp::requested(spec) {
        Some("a relativistic or ECP method")
    } else if spec.engine.interaction.is_some()
        || spec.engine.exchange.is_some()
        || spec.engine.screening.is_some()
        || spec.engine.cholesky_threshold.is_some()
    {
        Some(
            "another two-electron route (engine.interaction, exchange, screening or a Cholesky threshold)",
        )
    } else if spec.task.target.is_some()
        || spec.task.budget.is_some()
        || spec.task.learned.is_some()
    {
        Some("the accuracy contract (task.target, budget or learned)")
    } else if spec.method.basis.contains('[') {
        Some("a basis-set ladder")
    } else {
        None
    };
    if let Some(other) = other {
        return Err(refuse(format!("{subject} with {other}"), hint));
    }
    let task = &spec.task;
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.localize", task.localize.is_some()),
        ("task.irreps", task.irreps),
        ("task.bond_orders", task.bond_orders),
        ("task.charges", task.charges.is_some()),
        ("task.multipoles", task.multipoles.is_some()),
        ("task.cubes", !task.cubes.is_empty()),
        ("task.molden", task.molden),
        ("task.fchk", task.fchk),
        ("task.fcidump", task.fcidump),
        ("task.operators", task.operators.is_some()),
    ];
    if let Some((field, _)) = asked.iter().find(|(_, set)| *set) {
        return Err(refuse(
            format!("{field} with {subject}"),
            "the distributed route computes the energy with the default Mulliken and Löwdin \
             populations; the analyses and exports of the reference have not been run on it. \
             Request them on a job without the workers",
        ));
    }
    Ok(())
}

/// Check the worker list of a quantum `simulate` request
/// (`simulate.workers`): addresses as `host:port`, none named twice, and a
/// power of two of them — the statevector is sharded by its top qubits.
///
/// # Errors
/// `INVALID_INPUT` naming `field`.
pub(crate) fn check_statevector_workers(workers: &[String], field: &str) -> Result<()> {
    for (i, address) in workers.iter().enumerate() {
        check_address(address).map_err(|error| match error {
            QError::InvalidInput { message, .. } => invalid(field, message),
            other => other,
        })?;
        if workers[..i].contains(address) {
            return Err(invalid(
                field,
                format!("{address:?} is named twice; one session per worker"),
            ));
        }
    }
    if !workers.is_empty() && !workers.len().is_power_of_two() {
        return Err(invalid(
            field,
            format!(
                "a statevector is sharded by its top qubits over a power of two of workers; {} \
                 were named",
                workers.len()
            ),
        ));
    }
    Ok(())
}

/// A session with the workers of a quantum `simulate` request, at the
/// default timeouts, authenticated with the process's token as an RHF job's
/// is.
///
/// # Errors
/// A missing or malformed token, an address that does not resolve, an
/// unreachable or refusing worker, and cancellation.
pub(crate) fn statevector_session(ctx: &Ctx, workers: &[String]) -> Result<Session> {
    let request = Request {
        workers: workers.to_vec(),
        tiling: Tiling::EXACT,
        timeouts: Timeouts::default(),
        record: Mutex::new(None),
    };
    let renamed = |error: QError| match error {
        QError::InvalidInput { message, .. } => invalid("simulate.workers", message),
        other => other,
    };
    let cluster = Cluster {
        workers: addresses(&request).map_err(renamed)?,
        token: token(&request).map_err(renamed)?,
        timeouts: request.timeouts,
    };
    Session::connect(ctx, &cluster)
}

/// Parse one address as the job wrote it: `host:port`, the port numeric.
fn check_address(text: &str) -> Result<()> {
    let ok = text
        .rsplit_once(':')
        .is_some_and(|(host, port)| !host.is_empty() && port.parse::<u16>().is_ok_and(|p| p > 0));
    if ok {
        return Ok(());
    }
    Err(invalid(
        "engine.workers",
        format!("{text:?} is not \"host:port\" with a nonzero numeric port"),
    ))
}

fn seconds(field: &str, value: Option<f64>, default: Duration) -> Result<Duration> {
    match value {
        None => Ok(default),
        Some(v) if v.is_finite() && v > 0.0 && v < 86_400.0 => Ok(Duration::from_secs_f64(v)),
        Some(v) => Err(invalid(
            field,
            format!("a positive finite number of seconds below one day; got {v}"),
        )),
    }
}

/// The controls of a request, resolved; `None` when it names none.
///
/// # Errors
/// As [`validate_request`]'s [`QError::InvalidInput`] cases.
fn controls(spec: &JobSpec) -> Result<Option<(Tiling, Timeouts)>> {
    if !named(spec) {
        return Ok(None);
    }
    let engine = &spec.engine;
    for (i, address) in engine.workers.iter().enumerate() {
        check_address(address)?;
        if engine.workers[..i].contains(address) {
            return Err(invalid(
                "engine.workers",
                format!("{address:?} is named twice; one session per worker"),
            ));
        }
    }
    let tile_tasks = engine.tile_tasks.unwrap_or(1);
    if tile_tasks == 0 {
        return Err(invalid(
            "engine.tile_tasks",
            "a tile holds at least one task".into(),
        ));
    }
    let defaults = Timeouts::default();
    let timeouts = match engine.worker_timeouts.as_deref() {
        None => defaults,
        Some(_) if engine.workers.is_empty() => {
            return Err(invalid(
                "engine.worker_timeouts",
                "timeouts of the workers, and the job names none (engine.workers); a setting \
                 accepted and discarded is not offered"
                    .into(),
            ));
        }
        Some(block) => {
            let timeouts = Timeouts {
                connect: seconds(
                    "engine.worker_timeouts.connect_seconds",
                    block.connect_seconds,
                    defaults.connect,
                )?,
                heartbeat: seconds(
                    "engine.worker_timeouts.heartbeat_seconds",
                    block.heartbeat_seconds,
                    defaults.heartbeat,
                )?,
                silence: seconds(
                    "engine.worker_timeouts.silence_seconds",
                    block.silence_seconds,
                    defaults.silence,
                )?,
            };
            if timeouts.silence <= timeouts.heartbeat {
                return Err(invalid(
                    "engine.worker_timeouts.silence_seconds",
                    "a worker is declared lost after several heartbeats of silence; the silence \
                     must exceed the heartbeat interval"
                        .into(),
                ));
            }
            timeouts
        }
    };
    Ok(Some((
        Tiling {
            tile_tasks: tile_tasks as usize,
        },
        timeouts,
    )))
}

/// The request a job's controls describe, when the job takes the
/// distributed route: workers named, or a tile longer than one task.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Request>> {
    validate_request(spec)?;
    let Some((tiling, timeouts)) = controls(spec)? else {
        return Ok(None);
    };
    if spec.engine.workers.is_empty() && tiling == Tiling::EXACT {
        // One task per tile and nobody to send it to: the in-process build,
        // to the bit.
        return Ok(None);
    }
    Ok(Some(Request {
        workers: spec.engine.workers.clone(),
        tiling,
        timeouts,
        record: Mutex::new(None),
    }))
}

/// Write the identity-bearing control back: the tile length above one. The
/// worker list and the timeouts were dropped with the rest of the engine
/// block and stay out.
pub(crate) fn write_back(request: Option<&Request>, canonical: &mut JobSpec) {
    canonical.engine.tile_tasks = request.and_then(Request::identity_tile);
}

/// The session token: the one set in this process, else the environment.
fn token(request: &Request) -> Result<SessionToken> {
    if let Some(token) = TOKEN.lock().ok().and_then(|slot| slot.clone()) {
        return Ok(token);
    }
    match std::env::var(TOKEN_VARIABLE) {
        Ok(text) => SessionToken::from_hex(text.trim()),
        // Nobody to authenticate to: the coordinator computes alone.
        Err(_) if request.workers.is_empty() => SessionToken::generate(),
        Err(_) => Err(invalid(
            "engine.workers",
            format!(
                "the workers were started with a session token, and this process has none: set \
                 {TOKEN_VARIABLE} to the 64 hexadecimal digits the workers were given"
            ),
        )),
    }
}

fn addresses(request: &Request) -> Result<Vec<SocketAddr>> {
    request
        .workers
        .iter()
        .map(|text| {
            text.to_socket_addrs()
                .map_err(|e| QError::Io {
                    path: format!("worker {text}"),
                    message: e.to_string(),
                })?
                .next()
                .ok_or_else(|| {
                    invalid("engine.workers", format!("{text:?} resolves to no address"))
                })
        })
        .collect()
}

/// The session with the request's workers.
fn connect(ctx: &Ctx, request: &Request) -> Result<Session> {
    let cluster = Cluster {
        workers: addresses(request)?,
        token: token(request)?,
        timeouts: request.timeouts,
    };
    Session::connect(ctx, &cluster)
}

/// Keep the ledger of a run as `run.distributed`.
fn keep(request: &Request, ledger: &Ledger) {
    let record = DistributedRunInfo {
        workers: request.workers.clone(),
        tile_tasks: u32::try_from(request.tiling.tile_tasks).unwrap_or(u32::MAX),
        builds: ledger.builds,
        tiles_local: ledger.tiles_local,
        tiles_remote: ledger
            .tiles_remote
            .iter()
            .map(|(address, tiles)| WorkerTiles {
                address: address.to_string(),
                tiles: *tiles,
            })
            .collect(),
        lost: ledger
            .lost
            .iter()
            .map(|lost| format!("{} (build {}): {}", lost.address, lost.build, lost.reason))
            .collect(),
    };
    if let Ok(mut slot) = request.record.lock() {
        *slot = Some(record);
    }
}

/// The settings the provider driver takes: the native Fock build cleared
/// (the provider replaces it, and the driver refuses both at once).
fn provided(settings: ScfSettings) -> ScfSettings {
    ScfSettings {
        fock: FockBuild::Dense,
        keep_integrals: false,
        ..settings
    }
}

/// The distributed fitted build over the job's auxiliary basis, and the
/// record the native fit would have produced for it.
fn fitted(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    auxiliary: &'static str,
    request: &Request,
) -> Result<(DistributedDf, FittingInfo)> {
    let aux = BasisSet::build(auxiliary, mol)?;
    let df = DistributedDf::new(ctx, basis, &aux, request.tiling, connect(ctx, request)?)?;
    // As `qemicore_scf::driver::prepare` records its own fit.
    #[allow(clippy::cast_precision_loss, reason = "an atom count, far below 2^52")]
    let info = FittingInfo {
        auxiliary,
        naux: df.fitted().naux,
        naux_offered: df.fitted().naux_offered,
        compression: df.fitted().compression(),
        error_estimate: FITTING_ERROR_PER_ATOM * mol.atoms.len() as f64,
    };
    Ok((df, info))
}

/// The budget of a fitted state as the native fitted SCF writes it: the
/// provider driver's note on an interaction without the native kernel
/// replaced by the fit's own error term.
fn native_budget(
    budget: &mut qemicore_common::schema::error_term::Budget,
    df: &DistributedDf,
    info: &FittingInfo,
) {
    let note = format!(
        "approximation and screening error of the supplied two-electron interaction `{}`",
        df.identity()
    );
    budget.omitted.retain(|o| *o != note);
    budget.push(info.error_term());
}

/// Converge the closed-shell reference on the distributed build: the
/// integral-direct one, or the density-fitted one when the job's resolved
/// Fock build is fitted.
///
/// # Errors
/// A missing or malformed token, an unreachable or refusing worker, every
/// error of the distributed build and of the SCF, and cancellation.
pub(crate) fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    request: &Request,
) -> Result<RhfResult> {
    if let FockBuild::DensityFitted { auxiliary } = settings.fock {
        let (df, info) = fitted(ctx, mol, basis, auxiliary, request)?;
        let outcome = qemicore_dist::df::run_rhf(ctx, mol, basis, engine, provided(settings), &df)?;
        keep(request, &df.ledger());
        // A fitted Hamiltonian is not the native kernel, so the state is
        // taken over field by field, with the fit's record restored.
        let r = outcome.scf;
        let mut budget = r.budget;
        native_budget(&mut budget, &df, &info);
        return Ok(RhfResult {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_nuclear: r.energy_constant,
            orbital_energies: r.orbital_energies,
            coefficients: r.coefficients,
            density: r.density,
            iterations: r.iterations,
            residual: r.residual,
            n_occupied: r.n_occupied,
            budget,
            stability: r.stability,
            eri: None,
            fitting: Some(info),
            fit: None,
        });
    }
    let session = connect(ctx, request)?;
    let jk = DistributedJk::new(ctx, basis, Screening::default(), request.tiling, session)?;
    let outcome = qemicore_dist::run_rhf(ctx, mol, basis, engine, provided(settings), &jk)?;
    keep(request, &jk.ledger());
    // The distributed build declares the native kernel, so the state is an
    // ordinary closed-shell reference.
    outcome.molecular(Consumer::Gradient)
}

/// Converge the unrestricted reference on the distributed build, direct or
/// fitted as [`run_rhf`].
///
/// # Errors
/// As [`run_rhf`].
pub(crate) fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    request: &Request,
) -> Result<UhfResult> {
    if let FockBuild::DensityFitted { auxiliary } = settings.fock {
        let (df, info) = fitted(ctx, mol, basis, auxiliary, request)?;
        let outcome = qemicore_dist::df::run_uhf(ctx, mol, basis, engine, provided(settings), &df)?;
        keep(request, &df.ledger());
        let r = outcome.scf;
        let mut budget = r.budget;
        native_budget(&mut budget, &df, &info);
        return Ok(UhfResult {
            energy_total: r.energy_total,
            energy_electronic: r.energy_electronic,
            energy_nuclear: r.energy_constant,
            alpha: r.alpha,
            beta: r.beta,
            iterations: r.iterations,
            residual: r.residual,
            s_squared: r.s_squared,
            s_squared_exact: r.s_squared_exact,
            budget,
            stability: r.stability,
            fitting: Some(info),
        });
    }
    let session = connect(ctx, request)?;
    let jk = DistributedJk::new(ctx, basis, Screening::default(), request.tiling, session)?;
    let outcome = qemicore_dist::run_uhf(ctx, mol, basis, engine, provided(settings), &jk)?;
    keep(request, &jk.ledger());
    outcome.molecular(Consumer::Gradient)
}

/// Serve as a worker on `listen` (`host:port`; port 0 picks one) until
/// `ctx` is cancelled: the body of `qemicore worker`.
///
/// The token is the one set in this process, else `QEMICORE_DIST_TOKEN`,
/// which a worker refuses to start without. The address actually bound is
/// written to `out` as `listening on ADDR` and flushed before the first
/// connection is accepted, so a parent process can read it. Listening on a
/// routable address exposes the worker to anyone who can reach it and knows
/// the token, which travels in clear text.
///
/// # Errors
/// [`QError::InvalidInput`] for a missing or malformed token;
/// [`QError::Io`] when the address cannot be bound or `out` written;
/// [`QError::Cancelled`] when `ctx` is cancelled, which is how a worker
/// normally ends.
pub fn worker(ctx: &Ctx, listen: &str, out: &mut dyn std::io::Write) -> Result<()> {
    let token = match TOKEN.lock().ok().and_then(|slot| slot.clone()) {
        Some(token) => token,
        None => match std::env::var(TOKEN_VARIABLE) {
            Ok(text) => SessionToken::from_hex(text.trim())?,
            Err(_) => {
                return Err(invalid(
                    TOKEN_VARIABLE,
                    "a worker serves the coordinator that holds its session token; set it to 64 \
                     hexadecimal digits, the same in the coordinator's environment"
                        .into(),
                ));
            }
        },
    };
    let io = |e: std::io::Error| QError::Io {
        path: format!("worker {listen}"),
        message: e.to_string(),
    };
    let listener = std::net::TcpListener::bind(listen).map_err(io)?;
    let address = listener.local_addr().map_err(io)?;
    writeln!(out, "listening on {address}").map_err(io)?;
    out.flush().map_err(io)?;
    let options = qemicore_dist::WorkerOptions { token, fault: None };
    qemicore_dist::serve(&listener, &options, ctx)
}

/// The way through a refusal of the distributed build: the same job in
/// process, which has the same run id and energy.
pub(crate) fn remediation(
    error: &QError,
    spec: &JobSpec,
) -> Option<Vec<qemicore_common::schema::remediation::Remediation>> {
    use qemicore_common::schema::remediation::{PatchOp, Remediation};
    let QError::Unsupported { what, .. } = error else {
        return None;
    };
    if !named(spec) || !what.contains("distributed Fock build") {
        return None;
    }
    let engine = &spec.engine;
    let ops: Vec<PatchOp> = [
        ("/engine/workers", !engine.workers.is_empty()),
        ("/engine/tile_tasks", engine.tile_tasks.is_some()),
        ("/engine/worker_timeouts", engine.worker_timeouts.is_some()),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(path, _)| PatchOp::remove(path))
    .collect();
    Some(vec![Remediation::patch(
        "UNSUPPORTED",
        ops,
        "the same job with every Fock build in process",
    )])
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = Timeouts::default();
    serde_json::json!({
        "engine": "qemicore_dist: TCP workers, no MPI",
        "request": "engine.workers = [\"host:port\", ...] (qemicore worker --listen ADDR processes), optional engine.tile_tasks and engine.worker_timeouts {connect_seconds, heartbeat_seconds, silence_seconds}",
        "token": format!("the session token both sides read from {TOKEN_VARIABLE} (64 hexadecimal digits); a guard against cross-talk, not authentication, sent in clear text"),
        "offered": "method.method = \"RHF\", \"UHF\" or \"HF\" (closed or open shell), engine.fock = \"direct\" (shell-pair tiles: qemicore_dist::run_rhf / run_uhf) or \"df\" (auxiliary-function tiles over the job's auxiliary basis: qemicore_dist::DistributedDf with df::run_rhf / df::run_uhf), task.prop = \"energy\"",
        "distributed": "every Coulomb and exchange build of the SCF, its Newton steps and stability analysis; a UHF iteration's alpha and beta builds as one paired pass",
        "identity": "the worker list and the timeouts are not in the run id; engine.tile_tasks above 1 is (it reassociates the sums), and 1 is written back as absence",
        "determinism": "at one task per tile the energy is the in-process direct (or fitted) build's to the bit for any worker count, a worker lost mid-build included; a longer tile gives the same bits for any worker count; a fitted run carries the native fit's record (result.fitting) and budget term",
        "record": "run.distributed: workers, tile length, builds, tiles per worker, workers lost; provenance outside the cache audit's comparison",
        "default_timeouts_seconds": {
            "connect": defaults.connect.as_secs_f64(),
            "heartbeat": defaults.heartbeat.as_secs_f64(),
            "silence": defaults.silence.as_secs_f64()
        },
        "worker": "qemicore worker --listen ADDR prints `listening on ADDR` and serves until killed",
        "refused": "another method (ROHF among them), a functional, the dense Fock build, another property, a cell or another Hamiltonian, the accuracy contract, a basis-set ladder, the analyses and exports of the reference, timeouts without workers",
        "not_implemented": "a split fit (every worker holds the whole fitted tensor), DFT grids, correlated methods, ROHF, scheduler adapters, encryption and authentication, coordinator recovery"
    })
}
