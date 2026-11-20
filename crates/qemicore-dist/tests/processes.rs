//! Distributed `J`/`K` and RHF over separate worker processes.
//!
//! The workers are the `qemicore-dist-worker` binary of this crate, started
//! as child processes with one Rayon thread each and the session token in
//! their environment. Every equality is on bit patterns.

mod support;

use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::process::{Child, Command, Stdio};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dist::{Cluster, DistributedJk, Session, SessionToken, Tiling, run_rhf};
use qemicore_ints::{Direct, MdEngine, Screening};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::rhf;
use qemicore_tensor::mean_field::TwoElectron;

use support::{density, quick, same_bits, water};

/// A worker process, killed on drop.
struct Worker {
    child: Child,
    address: SocketAddr,
}

impl Worker {
    fn start(token: &SessionToken, extra: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_qemicore-dist-worker"))
            .args(["--listen", "127.0.0.1:0"])
            .args(extra)
            .env("QEMICORE_DIST_TOKEN", token.to_hex())
            .env("RAYON_NUM_THREADS", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn worker");
        let stdout = child.stdout.take().expect("stdout");
        let mut line = String::new();
        BufReader::new(stdout)
            .read_line(&mut line)
            .expect("first line");
        let address = line
            .trim()
            .strip_prefix("listening on ")
            .unwrap_or_else(|| panic!("unexpected first line {line:?}"))
            .parse()
            .expect("address");
        Self { child, address }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn connect(
    ctx: &Ctx,
    basis: &BasisSet,
    token: &SessionToken,
    workers: &[&Worker],
) -> DistributedJk {
    let cluster = Cluster {
        workers: workers.iter().map(|w| w.address).collect(),
        token: token.clone(),
        timeouts: quick(),
    };
    let session = Session::connect(ctx, &cluster).expect("connect");
    DistributedJk::new(ctx, basis, Screening::default(), Tiling::EXACT, session).expect("prepare")
}

/// Two and three processes: `J` and `K` are the in-process build's bits,
/// and the RHF is the native integral-direct RHF's.
#[test]
fn two_and_three_worker_processes_give_the_in_process_bits() {
    let ctx = Ctx::new();
    let mol = water();
    let token = SessionToken::generate().expect("token");
    let workers: Vec<Worker> = (0..3).map(|_| Worker::start(&token, &[])).collect();

    let wide = BasisSet::build("6-31G", &mol).expect("basis");
    let direct = Direct::new(&ctx, &wide, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");

    let minimal = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let native = rhf::run(
        &ctx,
        &mol,
        &minimal,
        &engine,
        ScfSettings {
            fock: FockBuild::Direct,
            ..ScfSettings::default()
        },
    )
    .expect("native direct");

    for count in [2, 3] {
        let these: Vec<&Worker> = workers.iter().take(count).collect();
        let jk = connect(&ctx, &wide, &token, &these);
        let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
        same_bits(&dj, &j, &format!("J, {count} processes"));
        same_bits(&dk, &k, &format!("K, {count} processes"));
        let ledger = jk.ledger();
        assert_eq!(ledger.tiles_local, 0);
        assert!(
            ledger.tiles_remote.iter().all(|&(_, t)| t > 0),
            "{ledger:?}"
        );
        drop(jk);

        let jk = connect(&ctx, &minimal, &token, &these);
        let got = run_rhf(&ctx, &mol, &minimal, &engine, ScfSettings::default(), &jk).expect("rhf");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            native.energy_total.to_bits(),
            "{count} processes"
        );
        assert_eq!(got.scf.iterations, native.iterations);
        same_bits(&got.scf.coefficients, &native.coefficients, "coefficients");
    }
}

/// A process that exits in the middle of a build, as a crashed node would.
#[test]
fn a_worker_process_that_dies_mid_build_changes_nothing() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let steady = Worker::start(&token, &[]);
    let mut dying = Worker::start(&token, &["--abandon-after", "1"]);
    let other = Worker::start(&token, &[]);
    let jk = connect(&ctx, &basis, &token, &[&steady, &dying, &other]);
    let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&dj, &j, "J");
    same_bits(&dk, &k, "K");
    let ledger = jk.ledger();
    assert_eq!(ledger.lost.len(), 1, "{ledger:?}");
    assert_eq!(ledger.lost[0].address, dying.address);
    let status = dying.child.wait().expect("exit");
    assert_eq!(status.code(), Some(3), "the worker exits as it was told to");
}

/// A process killed between builds is noticed at the next one.
#[test]
fn a_killed_worker_process_is_routed_around() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let keep = Worker::start(&token, &[]);
    let mut victim = Worker::start(&token, &[]);
    let jk = connect(&ctx, &basis, &token, &[&keep, &victim]);
    victim.child.kill().expect("kill");
    victim.child.wait().expect("reap");
    let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&dj, &j, "J");
    same_bits(&dk, &k, "K");
    let ledger = jk.ledger();
    assert_eq!(ledger.lost.len(), 1, "{ledger:?}");
    assert_eq!(jk.live_workers(), 1);
}
