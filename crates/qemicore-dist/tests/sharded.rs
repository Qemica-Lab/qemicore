//! A statevector sharded over workers: threads here, separate processes at
//! the end of the file.
//!
//! Every equality is on bit patterns, against the in-process
//! `qemicore_sim::statevector::run` on the same circuit and seed. Registers
//! are 8 to 10 qubits, and 12–14 (at most 256 KiB) where a shard must hold a
//! whole reduction grain (`2^12` amplitudes) for the workers to reduce it
//! themselves, and where the grains are enough for their fold order to show.

mod support;

use std::io::{BufRead, BufReader};
use std::net::{SocketAddr, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dist::statevector::Output;
use qemicore_dist::wire::{self, Frame, Message, PeerRefusal, Watch};
use qemicore_dist::{
    Cluster, DistributedStatevector, Exchange, Fault, Session, SessionToken, ShardOptions, Timeouts,
};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::program::Node;
use qemicore_qir::{qpe, trotter};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::{self, Options};

use support::{Threads, quick};

const SEED: u64 = 0x5eed;

fn options() -> Options {
    Options {
        seed: Some(SEED),
        ..Options::default()
    }
}

fn simulator(ctx: &Ctx, token: &SessionToken, addresses: &[SocketAddr]) -> DistributedStatevector {
    simulator_with(ctx, token, addresses, quick())
}

fn simulator_with(
    ctx: &Ctx,
    token: &SessionToken,
    addresses: &[SocketAddr],
    timeouts: Timeouts,
) -> DistributedStatevector {
    let cluster = Cluster {
        workers: addresses.to_vec(),
        token: token.clone(),
        timeouts,
    };
    let session = Session::connect(ctx, &cluster).expect("connect");
    DistributedStatevector::new(session).expect("power of two")
}

fn same_amplitudes(got: &[Complex], want: &[Complex], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            (a.re.to_bits(), a.im.to_bits()),
            (b.re.to_bits(), b.im.to_bits()),
            "{what}: amplitude {i}: {a:?} vs {b:?}"
        );
    }
}

fn below(rng: &mut SplitMix64, n: usize) -> usize {
    usize::try_from(rng.next_u64() % n as u64).expect("below n")
}

/// `k` distinct qubits of `n`.
fn distinct(rng: &mut SplitMix64, n: usize, k: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(k);
    while out.len() < k {
        let q = below(rng, n);
        if !out.contains(&q) {
            out.push(q);
        }
    }
    out
}

/// A random circuit: Clifford+T, and with `rotations` the four rotations,
/// with mid-circuit measurements, resets, a conditioned gate and a global
/// phase.
fn random_circuit(n: usize, length: usize, seed: u64, rotations: bool) -> Circuit {
    let mut rng = SplitMix64::new(seed);
    let clbits = 4;
    let mut c = Circuit::new(n, clbits).expect("circuit");
    // Spread amplitude over the whole register first, so that no shard is
    // trivially zero; with rotations, unevenly, so that sums of squared
    // amplitudes round and their order shows in the bits.
    for q in 0..n {
        c.gate(Gate::H, &[q]).expect("h");
        if rotations {
            c.gate(Gate::Ry(0.3 + 0.17 * q as f64), &[q]).expect("ry");
        }
    }
    let one = [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::Sx,
        Gate::Sxdg,
        Gate::T,
        Gate::Tdg,
    ];
    for _ in 0..length {
        let angle = (rng.next_f64() - 0.5) * 6.0;
        let pick = below(&mut rng, if rotations { 20 } else { 16 });
        let (gate, arity) = match pick {
            0..=9 => (one[pick], 1),
            10 => (Gate::Cx, 2),
            11 => (Gate::Cy, 2),
            12 => (Gate::Cz, 2),
            13 => (Gate::Swap, 2),
            14 => (Gate::Ccx, 3),
            15 => (Gate::Ccz, 3),
            16 => (Gate::Rx(angle), 1),
            17 => (Gate::Ry(angle), 1),
            18 => (Gate::Rz(angle), 1),
            _ => (Gate::Phase(angle), 1),
        };
        let qubits = distinct(&mut rng, n, arity);
        c.gate(gate, &qubits).expect("gate");
        match below(&mut rng, 40) {
            0 => {
                let q = below(&mut rng, n);
                c.measure(q, below(&mut rng, clbits)).expect("measure");
            }
            1 => {
                c.reset(below(&mut rng, n)).expect("reset");
            }
            2 => {
                let q = below(&mut rng, n);
                c.gate_if(below(&mut rng, clbits), Gate::H, &[q])
                    .expect("conditioned");
            }
            _ => {}
        }
    }
    c.add_global_phase(0.375).expect("phase");
    c
}

/// Strings that act on local and on sharded qubits alike, Y included.
fn strings(n: usize, seed: u64) -> Vec<PauliString> {
    let mut rng = SplitMix64::new(seed);
    let mask = (1u64 << n) - 1;
    let top = 1u64 << (n - 1);
    let mut out = vec![
        PauliString { x: 0, z: 1 },
        PauliString { x: top, z: 0 },
        PauliString { x: top | 1, z: top },
        PauliString { x: mask, z: mask },
    ];
    for _ in 0..4 {
        out.push(PauliString {
            x: rng.next_u64() & mask,
            z: rng.next_u64() & mask,
        });
    }
    out
}

fn sum_of(n: usize, strings: &[PauliString]) -> PauliSum {
    let mut sum = PauliSum::new(n).expect("sum");
    for (k, s) in strings.iter().enumerate() {
        sum.add(*s, Complex::new(0.25 + 0.1 * k as f64, 0.0));
    }
    sum
}

/// The run, every query and the gathered state against the in-process run.
fn check_against(
    ctx: &Ctx,
    sim: &mut DistributedStatevector,
    circuit: &Circuit,
    reference: &statevector::Output,
    what: &str,
) -> Output {
    let out = sim.run(ctx, circuit, &options()).expect("run");
    assert_eq!(out.clbits, reference.clbits, "{what}: classical bits");
    assert_eq!(out.measurements, reference.measurements, "{what}");
    assert_eq!(out.resets, reference.resets, "{what}");
    let n = circuit.qubits();
    let state = &reference.state;
    same_amplitudes(
        &sim.amplitudes(ctx).expect("gather"),
        state.amplitudes(),
        what,
    );
    assert_eq!(
        sim.norm_squared(ctx).expect("norm").to_bits(),
        state.norm_squared().to_bits(),
        "{what}: norm"
    );
    for q in [0, n / 2, n - 1] {
        assert_eq!(
            sim.probability_one(ctx, q).expect("p1").to_bits(),
            state.probability_one(q).expect("p1").to_bits(),
            "{what}: P(q{q} = 1)"
        );
    }
    let strings = strings(n, 99);
    for s in &strings {
        assert_eq!(
            sim.expectation(ctx, s).expect("expectation").to_bits(),
            state.expectation(s).expect("expectation").to_bits(),
            "{what}: <{s:?}>"
        );
    }
    let sum = sum_of(n, &strings);
    let got = sim.expectation_sum(ctx, &sum).expect("sum");
    let want = state.expectation_sum(ctx, &sum).expect("sum");
    assert_eq!(
        (got.re.to_bits(), got.im.to_bits()),
        (want.re.to_bits(), want.im.to_bits()),
        "{what}: <H>"
    );
    out
}

/// Random circuits over the whole gate set, with mid-circuit measurements:
/// one, two and four shards on workers, and the coordinator alone, are all
/// the in-process run to the bit — amplitudes, outcomes and every reduction.
#[test]
fn random_circuits_are_the_in_process_run_bit_for_bit_at_one_two_and_four_shards() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    for (n, length, seed, rotations) in [(8, 160, 1, false), (10, 160, 2, true)] {
        let circuit = random_circuit(n, length, seed, rotations);
        let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
        for count in [0, 1, 2, 4] {
            let workers = Threads::start(&token, &vec![None; count]);
            let mut sim = simulator(&ctx, &token, &workers.addresses);
            let what = format!("{n} qubits, {count} workers");
            let out = check_against(&ctx, &mut sim, &circuit, &reference, &what);
            assert_eq!(out.shards, count.max(1), "{what}");
            assert_eq!(out.on_workers, count > 0, "{what}");
            assert_eq!(out.restarts, 0, "{what}");
            if count >= 2 {
                assert!(out.traffic.exchanges > 0, "{what}: {:?}", out.traffic);
            } else {
                assert_eq!(out.traffic.exchanges, 0, "{what}");
                assert_eq!(out.traffic.amplitudes_in, 0, "{what}");
            }
            assert!(sim.ledger().lost.is_empty(), "{what}");
        }
    }
}

/// Shards of a whole reduction grain reduce on the workers, the bilinear
/// form with X on a sharded qubit through a relayed partner shard; smaller
/// shards are assembled grain by grain. Both are the in-process bits.
#[test]
fn whole_grain_shards_reduce_on_the_workers_and_smaller_ones_here() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    // At 14 qubits there are four grains, the fewest whose fold order shows
    // in the bits (two partials add the same either way round).
    for (n, counts, length) in [(12, [1, 2], 60), (13, [2, 4], 60), (14, [2, 4], 30)] {
        let circuit = random_circuit(n, length, 7 + n as u64, true);
        let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
        for count in counts {
            let workers = Threads::start(&token, &vec![None; count]);
            let mut sim = simulator(&ctx, &token, &workers.addresses);
            check_against(
                &ctx,
                &mut sim,
                &circuit,
                &reference,
                &format!("{n} qubits, {count} workers"),
            );
        }
    }
}

/// A Heisenberg-like chain with a field on every qubit.
fn hamiltonian(n: usize) -> PauliSum {
    let mut h = PauliSum::new(n).expect("h");
    for q in 0..n - 1 {
        let pair = 0b11u64 << q;
        h.add(PauliString { x: pair, z: 0 }, Complex::real(0.5));
        h.add(PauliString { x: pair, z: pair }, Complex::real(0.4));
        h.add(PauliString { x: 0, z: pair }, Complex::real(0.3));
    }
    for q in 0..n {
        h.add(
            PauliString { x: 0, z: 1 << q },
            Complex::real(0.1 * (q + 1) as f64),
        );
    }
    h
}

/// Phase estimation of a Trotter step, and a Trotter evolution on eight
/// qubits, both lowered by `qemicore_qir`: the same bits at one, two and four
/// shards as in process, outcomes and energy included.
#[test]
fn phase_estimation_and_trotter_circuits_from_qir_are_bitwise_shard_invariant() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");

    let system = hamiltonian(4);
    let formula =
        trotter::ProductFormula::new(&system, 0.7, trotter::Options { order: 2, steps: 1 })
            .expect("formula");
    let estimation = qpe::run(
        &ctx,
        &Node::ProductFormula(formula),
        qpe::Options {
            bits: 4,
            measure: true,
        },
    )
    .expect("qpe");
    let mut prepared =
        Circuit::new(estimation.circuit.qubits(), estimation.circuit.clbits()).expect("circuit");
    prepared.gate(Gate::X, &[0]).expect("x");
    prepared.gate(Gate::H, &[1]).expect("h");
    prepared.append(&estimation.circuit).expect("append");
    let qpe_qubits = prepared.qubits();
    assert!((8..=10).contains(&qpe_qubits), "{qpe_qubits} qubits");

    let chain = hamiltonian(8);
    let evolution =
        trotter::run(&ctx, &chain, 0.4, trotter::Options { order: 2, steps: 2 }).expect("trotter");
    let mut neel = Circuit::new(8, 0).expect("circuit");
    for q in (0..8).step_by(2) {
        neel.gate(Gate::X, &[q]).expect("x");
    }
    neel.gate(Gate::H, &[7]).expect("h");
    neel.append(&evolution.circuit).expect("append");

    let qpe_ref = statevector::run(&ctx, &prepared, &options()).expect("qpe in process");
    let neel_ref = statevector::run(&ctx, &neel, &options()).expect("trotter in process");
    let energy = neel_ref
        .state
        .expectation_sum(&ctx, &chain)
        .expect("energy");
    for count in [1, 2, 4] {
        let workers = Threads::start(&token, &vec![None; count]);
        let mut sim = simulator(&ctx, &token, &workers.addresses);
        let out = sim.run(&ctx, &prepared, &options()).expect("qpe");
        assert_eq!(out.clbits, qpe_ref.clbits, "{count} workers: phase bits");
        same_amplitudes(
            &sim.amplitudes(&ctx).expect("gather"),
            qpe_ref.state.amplitudes(),
            &format!("QPE, {count} workers"),
        );
        sim.run(&ctx, &neel, &options()).expect("trotter");
        same_amplitudes(
            &sim.amplitudes(&ctx).expect("gather"),
            neel_ref.state.amplitudes(),
            &format!("Trotter, {count} workers"),
        );
        let got = sim.expectation_sum(&ctx, &chain).expect("energy");
        assert_eq!(got.re.to_bits(), energy.re.to_bits(), "{count} workers");
    }
}

/// A worker that drops its connection mid-circuit: the circuit restarts on
/// the largest power of two of the survivors and ends in the same bits.
#[test]
fn a_worker_lost_mid_circuit_restarts_the_run_on_the_survivors() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let circuit = random_circuit(9, 120, 3, true);
    let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");

    let abandon = Some(Fault::Abandon { after: 5 });
    let workers = Threads::start(&token, &[None, abandon, None, None]);
    let mut sim = simulator(&ctx, &token, &workers.addresses);
    let out = sim.run(&ctx, &circuit, &options()).expect("run");
    assert_eq!(out.restarts, 1, "{out:?}");
    assert_eq!(out.shards, 2, "three left, two used");
    assert_eq!(out.clbits, reference.clbits);
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "after a loss",
    );
    let ledger = sim.ledger();
    assert_eq!(ledger.lost.len(), 1, "{ledger:?}");
    assert_eq!(ledger.lost[0].address, workers.addresses[1]);
    assert_eq!(sim.live_workers(), 3);

    // A hung worker is dropped after the silence limit.
    let stall = Some(Fault::Stall { after: 2 });
    let workers = Threads::start(&token, &[None, stall]);
    let mut sim = simulator(&ctx, &token, &workers.addresses);
    let out = sim.run(&ctx, &circuit, &options()).expect("run");
    assert_eq!((out.restarts, out.shards), (1, 1), "{out:?}");
    assert!(
        sim.ledger().lost[0]
            .reason
            .contains("no message or heartbeat"),
        "{:?}",
        sim.ledger()
    );
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "after a stall",
    );

    // Every worker gone: the coordinator finishes alone.
    let early = Some(Fault::Abandon { after: 1 });
    let workers = Threads::start(&token, &[early, early]);
    let mut sim = simulator(&ctx, &token, &workers.addresses);
    let out = sim.run(&ctx, &circuit, &options()).expect("run");
    assert!(!out.on_workers, "{out:?}");
    assert_eq!(sim.live_workers(), 0);
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "on the coordinator",
    );
}

/// Cancellation before a run, and while a run waits on a hung worker.
#[test]
fn cancellation_stops_a_run() {
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None, Some(Fault::Stall { after: 1 })]);
    let ctx = Ctx::new();
    let patient = Timeouts {
        silence: Duration::from_mins(2),
        ..quick()
    };
    let mut sim = simulator_with(&ctx, &token, &workers.addresses, patient);
    let circuit = random_circuit(8, 80, 4, false);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let err = sim
        .run(&cancelled, &circuit, &options())
        .expect_err("cancelled before");
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");

    let started = Instant::now();
    let canceller = ctx.clone();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        canceller.cancel_token().cancel();
    });
    let err = sim
        .run(&ctx, &circuit, &options())
        .expect_err("cancelled during");
    timer.join().expect("timer");
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
    assert!(started.elapsed() < Duration::from_secs(30));
    // The hung worker had a request in flight; it is out of the session.
    assert_eq!(sim.live_workers(), 1);
    let err = sim.norm_squared(&Ctx::new()).expect_err("nothing held");
    assert!(err.to_string().contains("run a circuit first"), "{err}");
}

/// Worker counts that are not a power of two, and more shards than half the
/// register's amplitudes, are refused by name.
#[test]
fn refusals_are_named() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let three = Threads::start(&token, &[None, None, None]);
    let cluster = Cluster {
        workers: three.addresses.clone(),
        token: token.clone(),
        timeouts: quick(),
    };
    let session = Session::connect(&ctx, &cluster).expect("connect");
    let err = DistributedStatevector::new(session).expect_err("three");
    let QError::InvalidInput { field, message } = &err else {
        panic!("not a refusal: {err}");
    };
    assert_eq!(field, "dist.workers");
    assert!(message.contains("power of two"), "{message}");

    let four = Threads::start(&token, &[None; 4]);
    let mut tiny = Circuit::new(2, 0).expect("circuit");
    tiny.gate(Gate::H, &[1]).expect("h");
    let cluster = Cluster {
        workers: four.addresses.clone(),
        ..cluster
    };
    let session = Session::connect(&ctx, &cluster).expect("connect");
    let err =
        qemicore_dist::statevector::run(&ctx, session, &tiny, &options()).expect_err("w > n - 1");
    let QError::InvalidInput { field, message } = &err else {
        panic!("not a refusal: {err}");
    };
    assert_eq!(field, "dist.workers");
    assert!(message.contains("w = 2 > n − 1 = 1"), "{message}");
    let mut sim = simulator(&ctx, &token, &four.addresses);
    // Three qubits over four shards is allowed: one local qubit each.
    let mut small = Circuit::new(3, 0).expect("circuit");
    small
        .gate(Gate::H, &[2])
        .expect("h")
        .gate(Gate::Cx, &[2, 0])
        .expect("cx");
    let reference = statevector::run(&ctx, &small, &options()).expect("in process");
    sim.run(&ctx, &small, &options()).expect("w = n - 1");
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "three qubits, four shards",
    );
    let err = sim.probability_one(&ctx, 3).expect_err("qubit");
    assert!(matches!(err, QError::InvalidInput { .. }), "{err}");
}

/// A worker process, killed on drop.
struct Process {
    child: Child,
    address: SocketAddr,
}

impl Process {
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

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Four worker processes: the in-process bits; a process that exits
/// mid-circuit and one killed after the run (noticed by the next query, which
/// re-runs the circuit) leave them unchanged.
#[test]
fn worker_processes_hold_the_in_process_state_through_a_crash_and_a_kill() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let circuit = random_circuit(10, 120, 5, true);
    let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
    let want = reference
        .state
        .expectation_sum(&ctx, &hamiltonian(10))
        .expect("energy");

    let steady: Vec<Process> = (0..4).map(|_| Process::start(&token, &[])).collect();
    let addresses: Vec<SocketAddr> = steady.iter().map(|p| p.address).collect();
    let mut sim = simulator(&ctx, &token, &addresses);
    check_against(&ctx, &mut sim, &circuit, &reference, "four processes");
    drop(sim);

    let mut dying = Process::start(&token, &["--abandon-after", "6"]);
    let mut victim = Process::start(&token, &[]);
    let keep = Process::start(&token, &[]);
    let other = Process::start(&token, &[]);
    let addresses = [keep.address, dying.address, victim.address, other.address];
    let mut sim = simulator(&ctx, &token, &addresses);
    let out = sim.run(&ctx, &circuit, &options()).expect("run");
    assert_eq!((out.restarts, out.shards), (1, 2), "{out:?}");
    assert_eq!(out.clbits, reference.clbits);
    assert_eq!(dying.child.wait().expect("exit").code(), Some(3));
    // Ranks follow connection order: the victim holds shard 1 of the two.
    victim.child.kill().expect("kill");
    victim.child.wait().expect("reap");
    let got = sim.expectation_sum(&ctx, &hamiltonian(10)).expect("energy");
    assert_eq!(got.re.to_bits(), want.re.to_bits());
    assert_eq!(sim.output().expect("held").restarts, 2);
    assert_eq!(sim.ledger().lost.len(), 2, "{:?}", sim.ledger());
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "after a crash and a kill",
    );
}

/// The modes a sharded run can be carried out in.
fn modes() -> Vec<(&'static str, ShardOptions)> {
    let peer = ShardOptions {
        exchange: Exchange::Peer,
        ..ShardOptions::default()
    };
    vec![
        ("relay", ShardOptions::default()),
        ("peer", peer),
        (
            "relay, remapped",
            ShardOptions {
                remap: Some(8),
                ..ShardOptions::default()
            },
        ),
        (
            "peer, remapped",
            ShardOptions {
                remap: Some(8),
                ..peer
            },
        ),
        (
            "peer, remapped, checkpointed",
            ShardOptions {
                remap: Some(8),
                checkpoint_every: Some(25),
                ..peer
            },
        ),
        (
            "relay, checkpointed",
            ShardOptions {
                checkpoint_every: Some(25),
                ..ShardOptions::default()
            },
        ),
    ]
}

fn simulator_in(
    ctx: &Ctx,
    token: &SessionToken,
    addresses: &[SocketAddr],
    mode: ShardOptions,
) -> DistributedStatevector {
    let cluster = Cluster {
        workers: addresses.to_vec(),
        token: token.clone(),
        timeouts: quick(),
    };
    let session = Session::connect(ctx, &cluster).expect("connect");
    DistributedStatevector::with_options(session, mode).expect("options")
}

/// Relayed, linked, remapped and checkpointed runs are all the in-process
/// run to the bit, at two and four shards, with mid-circuit measurements;
/// at 13 qubits the shards reduce themselves and a bilinear form reaching a
/// sharded qubit trades whole shards over the links.
#[test]
fn every_mode_is_the_in_process_run_bit_for_bit() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    for (n, length, seed, counts) in [(10, 160, 2, [2, 4]), (13, 60, 20, [2, 4])] {
        let circuit = random_circuit(n, length, seed, true);
        let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
        for count in counts {
            let workers = Threads::start(&token, &vec![None; count]);
            for (name, mode) in modes() {
                let mut sim = simulator_in(&ctx, &token, &workers.addresses, mode);
                let what = format!("{n} qubits, {count} workers, {name}");
                let out = check_against(&ctx, &mut sim, &circuit, &reference, &what);
                let t = out.traffic;
                assert_eq!((out.restarts, out.resumed), (0, 0), "{what}");
                assert!(t.exchanges + t.remaps > 0, "{what}: {t:?}");
                if mode.exchange == Exchange::Peer {
                    assert!(t.amplitudes_peer > 0, "{what}: {t:?}");
                } else {
                    assert_eq!(t.amplitudes_peer, 0, "{what}: {t:?}");
                }
                if mode.remap.is_some() {
                    assert!(t.remaps > 0, "{what}: {t:?}");
                    assert_eq!(t.remaps, t.unmaps, "{what}: every swap undone");
                } else {
                    assert_eq!(t.remaps, 0, "{what}");
                }
                assert_eq!(
                    t.checkpoints > 0,
                    mode.checkpoint_every.is_some(),
                    "{what}: {t:?}"
                );
            }
        }
    }
}

/// Layers of mixing gates on every qubit, sharded ones included, with no
/// measurement until the end.
fn layered(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0).expect("circuit");
    for layer in 0..layers {
        for q in 0..n {
            c.gate(Gate::H, &[q]).expect("h");
            c.gate(Gate::Rz(0.1 + 0.07 * (q + layer) as f64), &[q])
                .expect("rz");
        }
        for q in 0..n - 1 {
            c.gate(Gate::Cx, &[q, q + 1]).expect("cx");
        }
        c.gate(Gate::Ry(0.3), &[n - 1]).expect("ry");
        c.gate(Gate::Rx(-0.4), &[n - 2]).expect("rx");
    }
    c
}

/// Over links the amplitudes of an exchange no longer pass through the
/// coordinator, and remapping turns runs of gates on a sharded qubit into
/// local ones: the coordinator's bytes on the wire fall by orders of
/// magnitude, and the state is the same bits. The figures are printed for
/// the record (`--nocapture`).
#[test]
fn links_and_remapping_cut_the_coordinators_traffic() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let n = 12;
    let circuit = layered(n, 4);
    let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
    let workers = Threads::start(&token, &[None; 4]);
    let mut bytes = Vec::new();
    for (name, mode) in modes().into_iter().take(4) {
        let mut sim = simulator_in(&ctx, &token, &workers.addresses, mode);
        let out = sim.run(&ctx, &circuit, &options()).expect("run");
        same_amplitudes(
            &sim.amplitudes(&ctx).expect("gather"),
            reference.state.amplitudes(),
            name,
        );
        let t = out.traffic;
        eprintln!(
            "{n} qubits over 4 workers, {name}: coordinator {} bytes ({} out, {} in), \
             {} amplitudes worker-to-worker, {} exchanges, {} swaps",
            t.coordinator_bytes(),
            t.bytes_out,
            t.bytes_in,
            t.amplitudes_peer,
            t.exchanges,
            t.remaps + t.unmaps
        );
        bytes.push(t.coordinator_bytes());
    }
    let [relay, peer, relay_remapped, peer_remapped] = bytes[..] else {
        panic!("four modes");
    };
    assert!(peer * 10 < relay, "peer {peer} vs relay {relay}");
    assert!(relay_remapped < relay, "{relay_remapped} vs {relay}");
    assert!(peer_remapped <= peer, "{peer_remapped} vs {peer}");
}

/// A worker lost mid-circuit with checkpoints on: the run resumes from the
/// last checkpoint on the survivors — the lost shard rebuilt from its
/// buddy's copy — in relay and in peer mode, and ends in the in-process
/// bits. Without checkpoints the same loss restarts from |0…0⟩.
#[test]
fn a_lost_worker_resumes_from_the_last_checkpoint() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let circuit = random_circuit(10, 160, 3, true);
    let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
    for (name, mode) in modes() {
        let abandon = Some(Fault::Abandon { after: 40 });
        let workers = Threads::start(&token, &[None, abandon, None, None]);
        let mut sim = simulator_in(&ctx, &token, &workers.addresses, mode);
        let out = sim.run(&ctx, &circuit, &options()).expect("run");
        assert_eq!(out.clbits, reference.clbits, "{name}");
        assert_eq!(
            (out.restarts, out.shards),
            (1, 2),
            "{name}: {out:?} {:?}",
            sim.ledger()
        );
        let resumed = u32::from(mode.checkpoint_every.is_some());
        assert_eq!(out.resumed, resumed, "{name}: {out:?}");
        same_amplitudes(
            &sim.amplitudes(&ctx).expect("gather"),
            reference.state.amplitudes(),
            name,
        );
        assert_eq!(sim.ledger().lost.len(), 1, "{name}: {:?}", sim.ledger());
        assert_eq!(sim.ledger().lost[0].address, workers.addresses[1]);
    }
}

/// The next frame from a hand-driven worker that is not a heartbeat.
fn next_frame(stream: &mut TcpStream) -> Frame {
    let watch = Watch {
        silence: Some(Duration::from_secs(10)),
        stop: &|| false,
    };
    loop {
        let frame = wire::read_frame(stream, &watch).expect("reply");
        if frame.message != Message::Heartbeat {
            return frame;
        }
    }
}

fn ask(stream: &mut TcpStream, message: &Message) -> Frame {
    wire::write_frame(stream, message, &[]).expect("send");
    next_frame(stream)
}

/// A coordinator's connection to `address`, handshaken, with shard `rank`
/// of a 4-qubit, two-shard run `run` opened and a link listener asked for;
/// the connection and the listener's address.
fn open_for_links(
    address: SocketAddr,
    token: &SessionToken,
    run: u64,
    rank: u64,
) -> (TcpStream, SocketAddr) {
    let mut coordinator = TcpStream::connect(address).expect("connect");
    coordinator
        .set_read_timeout(Some(wire::SLICE))
        .expect("timeout");
    let hello = Message::Hello {
        protocol: wire::PROTOCOL_VERSION,
        token: token.to_hex(),
        heartbeat_ms: 50,
        version: "test".into(),
    };
    assert!(matches!(
        ask(&mut coordinator, &hello).message,
        Message::Welcome { .. }
    ));
    let open = Message::ShardOpen {
        run,
        qubits: 4,
        global: 1,
        rank,
    };
    assert_eq!(
        ask(&mut coordinator, &open).message,
        Message::ShardDone { run }
    );
    let Message::ShardPeerAddress { address, .. } =
        ask(&mut coordinator, &Message::ShardPeerListen { run }).message
    else {
        panic!("no link address");
    };
    (coordinator, address.parse().expect("address"))
}

/// Connect to a link listener as rank 0 and present a hello; the answer.
fn knock(address: SocketAddr, protocol: u32, token: &str, run: u64) -> Message {
    let mut peer = TcpStream::connect(address).expect("connect to the link listener");
    peer.set_read_timeout(Some(wire::SLICE)).expect("timeout");
    let hello = Message::PeerHello {
        protocol,
        token: token.into(),
        run,
        rank: 0,
    };
    wire::write_frame(&mut peer, &hello, &[]).expect("hello");
    next_frame(&mut peer).message
}

fn refused(message: Message) -> PeerRefusal {
    match message {
        Message::PeerRefused { reason } => reason,
        other => panic!("not refused: {other:?}"),
    }
}

/// A hand-written coordinator drives one worker into linking as rank 1 of
/// two, and plays rank 0: a wrong link token, a stranger's run and another
/// protocol are each refused by name, and the worker keeps waiting until the
/// right peer arrives.
#[test]
fn links_refuse_a_wrong_token_a_stranger_and_another_protocol() {
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None]);
    let run = 7;
    let (mut coordinator, address) = open_for_links(workers.addresses[0], &token, run, 1);
    let link_token = SessionToken::generate().expect("link token");
    // The table, sent without waiting: the worker answers only once linked.
    let table = Message::ShardPeerTable {
        run,
        token: link_token.to_hex(),
        addresses: vec!["127.0.0.1:9".into(), address.to_string()],
        silence_ms: 10_000,
    };
    wire::write_frame(&mut coordinator, &table, &[]).expect("table");
    let version = wire::PROTOCOL_VERSION;
    assert_eq!(
        refused(knock(address, version, &token.to_hex(), run)),
        PeerRefusal::Token,
        "the session token is not the link token"
    );
    assert!(matches!(
        refused(knock(address, version, &link_token.to_hex(), run + 1)),
        PeerRefusal::Stranger { message } if message.contains("run 8")
    ));
    assert_eq!(
        refused(knock(address, 2, &link_token.to_hex(), run)),
        PeerRefusal::ProtocolVersion {
            worker: version,
            peer: 2
        }
    );
    // The right token from 127.0.0.1, where the table says rank 0 is.
    assert_eq!(
        knock(address, version, &link_token.to_hex(), run),
        Message::PeerWelcome { run, rank: 1 }
    );
    assert_eq!(
        next_frame(&mut coordinator).message,
        Message::ShardDone { run }
    );
}

/// A table that hands rank 0 out at another address: a connection with the
/// right token from 127.0.0.1 is a stranger's, and when nobody else comes
/// the worker reports rank 0 lost, not itself.
#[test]
fn a_link_from_another_address_is_refused_and_the_absent_rank_reported_lost() {
    let token = SessionToken::generate().expect("token");
    let workers = Threads::start(&token, &[None]);
    let run = 8;
    let (mut coordinator, address) = open_for_links(workers.addresses[0], &token, run, 1);
    let link_token = SessionToken::generate().expect("link token");
    let table = Message::ShardPeerTable {
        run,
        token: link_token.to_hex(),
        addresses: vec!["127.0.0.2:9".into(), address.to_string()],
        silence_ms: 400,
    };
    wire::write_frame(&mut coordinator, &table, &[]).expect("table");
    assert!(matches!(
        refused(knock(address, wire::PROTOCOL_VERSION, &link_token.to_hex(), run)),
        PeerRefusal::Stranger { message } if message.contains("handed out at 127.0.0.2")
    ));
    assert!(matches!(
        next_frame(&mut coordinator).message,
        Message::ShardPeerLost {
            run: 8,
            rank: 0,
            ..
        }
    ));
}

/// Four worker processes linked with each other, remapping and
/// checkpointing: one exits mid-circuit and the run resumes from its
/// buddy's copy; another is killed after the run, and the next query
/// resumes from the last checkpoint before answering. The bits never move.
#[test]
fn linked_worker_processes_resume_from_checkpoints_through_a_crash_and_a_kill() {
    let ctx = Ctx::new();
    let token = SessionToken::generate().expect("token");
    let circuit = random_circuit(10, 120, 5, true);
    let reference = statevector::run(&ctx, &circuit, &options()).expect("in process");
    let want = reference
        .state
        .expectation_sum(&ctx, &hamiltonian(10))
        .expect("energy");
    let mode = ShardOptions {
        exchange: Exchange::Peer,
        remap: Some(8),
        checkpoint_every: Some(20),
    };

    let mut dying = Process::start(&token, &["--abandon-after", "30"]);
    let keep = Process::start(&token, &[]);
    let mut victim = Process::start(&token, &[]);
    let other = Process::start(&token, &[]);
    let addresses = [keep.address, dying.address, victim.address, other.address];
    let mut sim = simulator_in(&ctx, &token, &addresses, mode);
    let out = sim.run(&ctx, &circuit, &options()).expect("run");
    assert_eq!(
        (out.restarts, out.resumed, out.shards),
        (1, 1, 2),
        "{out:?}"
    );
    assert_eq!(out.clbits, reference.clbits);
    assert_eq!(dying.child.wait().expect("exit").code(), Some(3));
    // Ranks follow connection order among the survivors: the victim holds
    // shard 1 of the two, and its buddy (shard 0) holds its copy.
    victim.child.kill().expect("kill");
    victim.child.wait().expect("reap");
    let got = sim.expectation_sum(&ctx, &hamiltonian(10)).expect("energy");
    assert_eq!(got.re.to_bits(), want.re.to_bits());
    let held = sim.output().expect("held");
    assert_eq!((held.restarts, held.resumed), (2, 2), "{held:?}");
    same_amplitudes(
        &sim.amplitudes(&ctx).expect("gather"),
        reference.state.amplitudes(),
        "after a crash and a kill",
    );
}
