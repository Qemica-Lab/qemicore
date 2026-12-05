//! Distributed `J`/`K` and RHF over loopback, with workers on threads.
//!
//! Every assertion of equality here is on bit patterns. The workers are real
//! TCP peers speaking the full protocol; only the process boundary is
//! missing, which `processes.rs` adds.

mod support;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dist::wire::{self, Message, Refusal, Watch};
use qemicore_dist::{
    Cluster, DistributedJk, Fault, Session, SessionToken, Tiling, run_rhf, run_uhf,
};
use qemicore_ints::{Direct, MdEngine, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::{rhf, uhf};
use qemicore_tensor::mean_field::TwoElectron;

use support::{Threads, density, general, quick, same_bits, water};

fn distributed(
    ctx: &Ctx,
    basis: &BasisSet,
    token: &SessionToken,
    workers: &Threads,
    tiling: Tiling,
) -> DistributedJk {
    let cluster = Cluster {
        workers: workers.addresses.clone(),
        token: token.clone(),
        timeouts: quick(),
    };
    let session = Session::connect(ctx, &cluster).expect("connect");
    DistributedJk::new(ctx, basis, Screening::default(), tiling, session).expect("prepare")
}

/// At one task per tile the distributed build is the in-process one, bit for
/// bit, for zero to three workers and for every contraction the provider
/// offers.
#[test]
fn jk_is_the_in_process_build_bit_for_bit_at_zero_to_three_workers() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let n = direct.nbf();
    let (d, e, g) = (density(n), general(n), general(n));
    let antisymmetric = g.axpy(-1.0, &g.transpose()).expect("antisymmetric");
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let pair = direct
        .coulomb_exchange_pair(&ctx, &d, &e.axpy(1.0, &e.transpose()).expect("sym"))
        .expect("pair");
    let kg = direct.exchange(&ctx, &g).expect("general");
    let ka = direct
        .exchange(&ctx, &antisymmetric)
        .expect("antisymmetric");
    let token = SessionToken::generate().expect("token");
    for count in 0..=3 {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
        let what = format!("{count} workers");
        let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
        same_bits(&dj, &j, &format!("J, {what}"));
        same_bits(&dk, &k, &format!("K, {what}"));
        same_bits(
            &jk.build_j(&ctx, &d).expect("j"),
            &j,
            &format!("J alone, {what}"),
        );
        let g_matrix = jk.build_g(&ctx, &d).expect("g");
        same_bits(
            &g_matrix,
            &j.axpy(-0.5, &k).expect("g"),
            &format!("G, {what}"),
        );
        let sym = e.axpy(1.0, &e.transpose()).expect("sym");
        let (ja, ka_, jb, kb) = jk.build_jk_pair(&ctx, &d, &sym).expect("pair");
        same_bits(&ja, &pair.0, &format!("J_a, {what}"));
        same_bits(&ka_, &pair.1, &format!("K_a, {what}"));
        same_bits(&jb, &pair.2, &format!("J_b, {what}"));
        same_bits(&kb, &pair.3, &format!("K_b, {what}"));
        same_bits(
            &jk.build_exchange_general(&ctx, &g).expect("kg"),
            &kg,
            &format!("general K, {what}"),
        );
        same_bits(
            &jk.build_exchange_antisymmetric(&ctx, &antisymmetric)
                .expect("ka"),
            &ka,
            &format!("antisymmetric K, {what}"),
        );
        let ledger = jk.ledger();
        assert!(ledger.lost.is_empty(), "{what}: {:?}", ledger.lost);
        if count == 0 {
            assert!(ledger.tiles_local > 0);
        } else {
            assert_eq!(ledger.tiles_local, 0, "{what}: the workers did the work");
            assert!(
                ledger.tiles_remote.iter().all(|&(_, t)| t > 0),
                "{what}: {ledger:?}"
            );
        }
    }
}

/// A longer tile reassociates the additions: the matrices move in the last
/// bits away from the in-process build, and not at all between worker counts.
#[test]
fn a_longer_tile_is_independent_of_the_worker_count() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let tiling = Tiling { tile_tasks: 4 };
    let mut first = None;
    for count in [0, 1, 3] {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = distributed(&ctx, &basis, &token, &workers, tiling);
        let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
        for (a, b) in dj
            .as_slice()
            .iter()
            .zip(j.as_slice())
            .chain(dk.as_slice().iter().zip(k.as_slice()))
        {
            assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0), "{a} vs {b}");
        }
        match &first {
            None => first = Some((dj, dk)),
            Some((fj, fk)) => {
                same_bits(&dj, fj, &format!("J, {count} workers against none"));
                same_bits(&dk, fk, &format!("K, {count} workers against none"));
            }
        }
        assert!(jk.identity().contains("4 task(s) per tile"));
    }
}

/// The distributed RHF is the native integral-direct RHF, to the bit, and the
/// same bits from two and three workers.
#[test]
fn rhf_is_the_native_direct_rhf_bit_for_bit() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let native = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            fock: FockBuild::Direct,
            ..ScfSettings::default()
        },
    )
    .expect("native direct");
    let dense = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("dense");
    assert!((native.energy_total - dense.energy_total).abs() < 1e-9);
    let token = SessionToken::generate().expect("token");
    for count in [2, 3] {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
        let got =
            run_rhf(&ctx, &mol, &basis, &engine, ScfSettings::default(), &jk).expect("distributed");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            native.energy_total.to_bits(),
            "{count} workers"
        );
        assert_eq!(got.scf.iterations, native.iterations);
        same_bits(&got.scf.coefficients, &native.coefficients, "coefficients");
        assert!(got.provider.native_kernel && got.provider.density_differences);
        assert!(jk.ledger().builds > 1);
    }
    let other = BasisSet::build("6-31G", &mol).expect("basis");
    let workers = Threads::start(&token, &[None]);
    let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
    let err = run_rhf(&ctx, &mol, &other, &engine, ScfSettings::default(), &jk).expect_err("basis");
    assert!(matches!(err, QError::InvalidInput { .. }), "{err}");
}

/// The distributed UHF — each iteration's α and β builds one paired pass —
/// is the native integral-direct UHF to the bit, at two and three workers.
#[test]
fn uhf_is_the_native_direct_uhf_bit_for_bit() {
    let ctx = Ctx::new();
    let water = water();
    let cation = Molecule::new(water.atoms.clone(), 1, 2).expect("cation");
    let basis = BasisSet::build("STO-3G", &cation).expect("basis");
    let engine = MdEngine::new();
    let direct = ScfSettings {
        fock: FockBuild::Direct,
        ..ScfSettings::default()
    };
    let native = uhf::run(&ctx, &cation, &basis, &engine, direct).expect("native direct");
    let token = SessionToken::generate().expect("token");
    for count in [2, 3] {
        let workers = Threads::start(&token, &vec![None; count]);
        let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
        let got = run_uhf(&ctx, &cation, &basis, &engine, ScfSettings::default(), &jk)
            .expect("distributed");
        assert_eq!(
            got.scf.energy_total.to_bits(),
            native.energy_total.to_bits(),
            "{count} workers: {} vs {}",
            got.scf.energy_total,
            native.energy_total
        );
        assert_eq!(got.scf.iterations, native.iterations);
        assert_eq!(got.scf.s_squared.to_bits(), native.s_squared.to_bits());
        same_bits(
            &got.scf.alpha.coefficients,
            &native.alpha.coefficients,
            "alpha coefficients",
        );
        same_bits(
            &got.scf.beta.coefficients,
            &native.beta.coefficients,
            "beta coefficients",
        );
        let ledger = jk.ledger();
        assert!(ledger.builds > 1 && ledger.tiles_local == 0, "{ledger:?}");
    }
}

/// A worker that drops its connection in the middle of a build: its tiles
/// go to the others and the matrices do not move.
#[test]
fn a_worker_abandoning_mid_build_changes_nothing() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None, Some(Fault::Abandon { after: 1 }), None]);
    let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
    let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&dj, &j, "J");
    same_bits(&dk, &k, "K");
    let ledger = jk.ledger();
    assert_eq!(ledger.lost.len(), 1, "{ledger:?}");
    assert_eq!(ledger.lost[0].address, workers.addresses[1]);
    assert_eq!(jk.live_workers(), 2);
    // The next build runs on the two that are left, to the same bits.
    let (dj, _) = jk.build_jk(&ctx, &d).expect("again");
    same_bits(&dj, &j, "J, second build");
}

/// A worker that keeps its connection but goes quiet is dropped after the
/// silence limit, and the matrices do not move.
#[test]
fn a_silent_worker_is_dropped_after_its_timeout() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[Some(Fault::Stall { after: 0 }), None]);
    let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
    let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&dj, &j, "J");
    same_bits(&dk, &k, "K");
    let ledger = jk.ledger();
    assert_eq!(ledger.lost.len(), 1, "{ledger:?}");
    assert!(
        ledger.lost[0].reason.contains("no message or heartbeat"),
        "{ledger:?}"
    );
}

/// With every worker gone, the coordinator computes the rest itself.
#[test]
fn with_every_worker_gone_the_coordinator_finishes_alone() {
    let ctx = Ctx::new();
    let basis = BasisSet::build("6-31G", &water()).expect("basis");
    let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
    let d = density(direct.nbf());
    let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
    let token = SessionToken::generate().expect("token");
    let abandon = Some(Fault::Abandon { after: 0 });
    let workers = Threads::start(&token, &[abandon, abandon]);
    let jk = distributed(&ctx, &basis, &token, &workers, Tiling::EXACT);
    let (dj, dk) = jk.build_jk(&ctx, &d).expect("jk");
    same_bits(&dj, &j, "J");
    same_bits(&dk, &k, "K");
    let ledger = jk.ledger();
    assert_eq!(ledger.lost.len(), 2);
    assert_eq!(ledger.tiles_local, direct.task_count() as u64);
    assert_eq!(jk.live_workers(), 0);
}

/// A worker that is started with the run and binds its port a moment later
/// is waited for; one that never listens is an error once the connect
/// timeout has passed, and not before.
#[test]
fn a_worker_not_yet_listening_is_waited_for_within_the_connect_timeout() {
    let token = SessionToken::generate().expect("token");
    // A port nobody listens on: bound once to learn it, then released.
    let address = TcpListener::bind("127.0.0.1:0")
        .expect("bind")
        .local_addr()
        .expect("address");
    let cluster = Cluster {
        workers: vec![address],
        token: token.clone(),
        timeouts: qemicore_dist::Timeouts {
            connect: Duration::from_millis(600),
            ..quick()
        },
    };
    let started = Instant::now();
    let err = Session::connect(&Ctx::new(), &cluster).expect_err("nobody listening");
    assert!(matches!(err, QError::Io { .. }), "{err}");
    assert!(
        started.elapsed() >= Duration::from_millis(400),
        "gave up after {:?}",
        started.elapsed()
    );

    let ctx = Ctx::new();
    let late = {
        let (ctx, token) = (ctx.clone(), token.clone());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            let listener = TcpListener::bind(address).expect("bind late");
            let options = qemicore_dist::WorkerOptions { token, fault: None };
            let _ = qemicore_dist::serve(&listener, &options, &ctx);
        })
    };
    let cluster = Cluster {
        timeouts: quick(),
        ..cluster
    };
    let session = Session::connect(&Ctx::new(), &cluster).expect("the late worker");
    assert_eq!(session.live(), 1);
    drop(session);
    ctx.cancel_token().cancel();
    late.join().expect("worker thread");
}

#[test]
fn a_wrong_token_is_refused_by_name() {
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None]);
    let cluster = Cluster {
        workers: workers.addresses.clone(),
        token: SessionToken::generate().expect("another token"),
        timeouts: quick(),
    };
    let err = Session::connect(&Ctx::new(), &cluster).expect_err("refused");
    let QError::InvalidInput { field, message } = &err else {
        panic!("not a refusal: {err}");
    };
    assert_eq!(field, "dist.workers[0]");
    assert!(message.contains("session token mismatch"), "{message}");
    // The worker is still serving: the right token is accepted afterwards.
    let cluster = Cluster {
        token: token.clone(),
        ..cluster
    };
    let session = Session::connect(&Ctx::new(), &cluster).expect("the right token");
    assert_eq!(session.live(), 1);
}

#[test]
fn a_protocol_mismatch_is_refused_by_name_on_both_sides() {
    // A coordinator from the future, written by hand.
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None]);
    let mut stream = TcpStream::connect(workers.addresses[0]).expect("connect");
    stream.set_read_timeout(Some(wire::SLICE)).expect("timeout");
    let hello = Message::Hello {
        protocol: 999,
        token: token.to_hex(),
        heartbeat_ms: 50,
        version: "future".into(),
    };
    wire::write_frame(&mut stream, &hello, &[]).expect("hello");
    let reply = wire::read_frame(
        &mut stream,
        &Watch {
            silence: Some(Duration::from_secs(10)),
            stop: &|| false,
        },
    )
    .expect("reply");
    assert_eq!(
        reply.message,
        Message::Refused {
            reason: Refusal::ProtocolVersion {
                worker: wire::PROTOCOL_VERSION,
                coordinator: 999
            }
        }
    );

    // A worker from the future, written by hand.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let address = listener.local_addr().expect("address");
    let fake = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().expect("accept");
        s.set_read_timeout(Some(wire::SLICE)).expect("timeout");
        let _ = wire::read_frame(
            &mut s,
            &Watch {
                silence: Some(Duration::from_secs(10)),
                stop: &|| false,
            },
        );
        let welcome = Message::Welcome {
            protocol: 999,
            version: "future".into(),
            pid: 0,
        };
        wire::write_frame(&mut s, &welcome, &[]).expect("welcome");
        s.flush().expect("flush");
    });
    let cluster = Cluster {
        workers: vec![address],
        token,
        timeouts: quick(),
    };
    let err = Session::connect(&Ctx::new(), &cluster).expect_err("refused");
    fake.join().expect("fake worker");
    assert!(
        err.to_string().contains("protocol version mismatch"),
        "{err}"
    );
    assert!(err.to_string().contains("version 999"), "{err}");
}

/// Cancellation before a build, and while a build waits on a hung worker.
#[test]
fn cancellation_stops_a_build() {
    let basis = BasisSet::build("STO-3G", &water()).expect("basis");
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[Some(Fault::Stall { after: 0 })]);
    let ctx = Ctx::new();
    let cluster = Cluster {
        workers: workers.addresses.clone(),
        token,
        timeouts: qemicore_dist::Timeouts {
            silence: Duration::from_mins(2),
            ..quick()
        },
    };
    let session = Session::connect(&ctx, &cluster).expect("connect");
    let jk = DistributedJk::new(&ctx, &basis, Screening::default(), Tiling::EXACT, session)
        .expect("prepare");
    let d = density(basis.n_functions());

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = jk.build_jk(&cancelled, &d).expect_err("cancelled before");
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");

    let started = Instant::now();
    let canceller = ctx.clone();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        canceller.cancel_token().cancel();
    });
    let err = jk.build_jk(&ctx, &d).expect_err("cancelled during");
    timer.join().expect("timer");
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "{:?}",
        started.elapsed()
    );
    // The hung worker had work in flight; it is out of the session.
    assert_eq!(jk.live_workers(), 0);
}
