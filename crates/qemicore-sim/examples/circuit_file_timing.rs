//! Wall-clock time of `statevector::run` on circuits read from text files.
//!
//! A timing record, not a test. Each file holds `qubits N` on its first line
//! and then one gate per line, `name [angle] q0 [q1 [q2]]`, with the names of
//! [`Gate::name`]. For every file the circuit is run from `|0…0⟩` on the
//! serial path and on the default rayon pool; the best of the repeats is
//! printed as one JSON line, with four amplitudes so another simulator's
//! result on the same file can be checked against it.
//!
//! ```sh
//! cargo run --release --offline -p qemicore-sim --example circuit_file_timing -- a.txt b.txt
//! ```
//!
//! `--local N` before the files sets `Options::local_qubits`, and `--local 0`
//! times one sweep a gate.

use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::statevector::{self, Options};

/// Stop repeating a row once this much time has been spent on it.
const ROW_BUDGET_SECONDS: f64 = 20.0;

/// Most repeats of one row.
const MAX_REPEATS: usize = 7;

fn parse(text: &str) -> Circuit {
    let mut lines = text.lines();
    let header = lines.next().expect("a header line");
    let qubits: usize = header
        .strip_prefix("qubits ")
        .expect("header reads 'qubits N'")
        .parse()
        .expect("a register size");
    let mut circuit = Circuit::new(qubits, 0).expect("a register within the limit");
    for line in lines {
        let mut words = line.split_whitespace();
        let Some(name) = words.next() else { continue };
        let mut angle = || -> f64 {
            words
                .next()
                .expect("an angle")
                .parse()
                .expect("a real angle")
        };
        let gate = match name {
            "h" => Gate::H,
            "x" => Gate::X,
            "y" => Gate::Y,
            "z" => Gate::Z,
            "s" => Gate::S,
            "sdg" => Gate::Sdg,
            "sx" => Gate::Sx,
            "t" => Gate::T,
            "tdg" => Gate::Tdg,
            "rx" => Gate::Rx(angle()),
            "ry" => Gate::Ry(angle()),
            "rz" => Gate::Rz(angle()),
            "p" => Gate::Phase(angle()),
            "cx" => Gate::Cx,
            "cz" => Gate::Cz,
            "swap" => Gate::Swap,
            "ccx" => Gate::Ccx,
            other => panic!("unknown gate {other}"),
        };
        let operands: Vec<usize> = words.map(|w| w.parse().expect("a qubit index")).collect();
        circuit.gate(gate, &operands).expect("valid operands");
    }
    circuit
}

/// Best time over the repeats, and the amplitudes at four fixed indices.
fn best(
    ctx: &Ctx,
    circuit: &Circuit,
    threshold: usize,
    local: usize,
) -> (f64, usize, Vec<[f64; 2]>) {
    let options = Options {
        seed: None,
        parallel_threshold_qubits: threshold,
        local_qubits: local,
    };
    let dim = 1usize << circuit.qubits();
    let (mut least, mut spent, mut repeats) = (f64::INFINITY, 0.0, 0);
    let mut probe = Vec::new();
    while repeats < MAX_REPEATS && (repeats < 2 || spent < ROW_BUDGET_SECONDS) {
        let start = Instant::now();
        let output = statevector::run(ctx, circuit, &options).expect("the circuit runs");
        let seconds = start.elapsed().as_secs_f64();
        least = least.min(seconds);
        spent += seconds;
        repeats += 1;
        let amplitudes = output.state.amplitudes();
        probe = [0, 1, dim / 3, dim - 1]
            .iter()
            .map(|&i| [amplitudes[i].re, amplitudes[i].im])
            .collect();
    }
    (least, repeats, probe)
}

fn main() {
    let ctx = Ctx::new();
    let threads = rayon::current_num_threads();
    // `--local N` sets `Options::local_qubits`; `--local 0` sweeps once a gate.
    let mut local = statevector::LOCAL_QUBITS;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--local" {
            local = args
                .next()
                .and_then(|n| n.parse().ok())
                .expect("--local takes a qubit count");
        } else {
            paths.push(arg);
        }
    }
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("a readable circuit file");
        let circuit = parse(&text);
        let name = std::path::Path::new(&path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("circuit");
        let (serial, serial_repeats, probe) = best(&ctx, &circuit, usize::MAX, local);
        let (pool, pool_repeats, _) = best(
            &ctx,
            &circuit,
            statevector::PARALLEL_THRESHOLD_QUBITS,
            local,
        );
        let amplitudes: Vec<String> = probe
            .iter()
            .map(|[re, im]| format!("[{re:e},{im:e}]"))
            .collect();
        println!(
            "{{\"name\":\"{name}\",\"qubits\":{},\"gates\":{},\"serial_s\":{serial:e},\
             \"serial_repeats\":{serial_repeats},\"pool_s\":{pool:e},\"pool_repeats\":{pool_repeats},\
             \"threads\":{threads},\"local_qubits\":{local},\"probe\":[{}]}}",
            circuit.qubits(),
            circuit.len(),
            amplitudes.join(",")
        );
    }
}
