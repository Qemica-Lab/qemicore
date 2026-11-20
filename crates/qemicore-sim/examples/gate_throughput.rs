//! Gates per second of the statevector backend at twenty qubits.
//!
//! A timing record, not a test: it asserts nothing about speed and is meant to
//! be run in release mode,
//!
//! ```sh
//! cargo run --release --offline -p qemicore-sim --example gate_throughput
//! ```
//!
//! For each kernel shape — a dense 2×2 matrix (`H`), a diagonal (`Rz`), a
//! phase on one half (`T`), an exchange (`X`) and a controlled exchange
//! (`Cx`) — the gate is applied to every qubit of a 20-qubit register in turn,
//! `SWEEPS` times over, and the wall-clock time is divided into the number of
//! gates. Each kernel is timed on the serial path, on a one-thread rayon pool
//! through the parallel path, and on the default pool, so the line shows both
//! the single-core kernel rate and what the threads add. A gate at 20 qubits
//! reads and writes all `2^20` amplitudes (16 MiB), so the amplitude rate is
//! the gate rate times `2^20`.
//!
//! A last table times `H` on single targets, serial, because the lowest
//! targets are where a pair of amplitudes is adjacent in memory and the loop
//! shape differs. The first sweep of every row is a warm-up and is not timed. The numbers
//! depend on the machine and its load; the example prints the thread count it
//! ran with so a recorded figure can say what it was measured on.

use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_qir::circuit::Gate;
use qemicore_sim::statevector::Statevector;

/// Register size the timing is taken at.
const QUBITS: usize = 20;

/// Timed passes over the register per row.
const SWEEPS: usize = 10;

/// How the gates are scheduled.
#[derive(Clone, Copy)]
enum Path {
    Serial,
    OneThread,
    DefaultPool,
}

impl Path {
    const fn label(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::OneThread => "parallel path, 1 thread",
            Self::DefaultPool => "parallel path, default pool",
        }
    }
}

/// One sweep: `gate` on every target in `targets`; a two-qubit gate is
/// controlled by the next qubit round the register.
fn sweep(state: &mut Statevector, gate: Gate, targets: &[usize]) {
    for &q in targets {
        if gate.arity() == 2 {
            state
                .apply_gate(gate, &[(q + 1) % QUBITS, q])
                .expect("valid operands");
        } else {
            state.apply_gate(gate, &[q]).expect("valid operand");
        }
    }
}

/// Gates per second for `gate` on `targets`, on `path`.
fn rate(ctx: &Ctx, gate: Gate, targets: &[usize], path: Path) -> f64 {
    let threshold = match path {
        Path::Serial => usize::MAX,
        Path::OneThread | Path::DefaultPool => 0,
    };
    let body = || {
        let mut state = Statevector::zero(ctx, QUBITS)
            .expect("a 20-qubit register fits")
            .with_parallel_threshold(threshold);
        // Spread the amplitude over every basis state so no kernel meets a
        // run of zeros.
        let all: Vec<usize> = (0..QUBITS).collect();
        sweep(&mut state, Gate::H, &all);
        sweep(&mut state, gate, targets);
        let start = Instant::now();
        for _ in 0..SWEEPS {
            sweep(&mut state, gate, targets);
        }
        let seconds = start.elapsed().as_secs_f64();
        std::hint::black_box(state.amplitudes()[1]);
        (SWEEPS * targets.len()) as f64 / seconds
    };
    match path {
        Path::OneThread => rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a one-thread pool")
            .install(body),
        Path::Serial | Path::DefaultPool => body(),
    }
}

fn main() {
    let ctx = Ctx::new();
    println!(
        "statevector gate throughput at {QUBITS} qubits ({} amplitudes, {SWEEPS} sweeps per row, \
         default pool {} threads)",
        1usize << QUBITS,
        rayon::current_num_threads()
    );
    let all: Vec<usize> = (0..QUBITS).collect();
    let mut total = (0.0, 0usize);
    for gate in [Gate::H, Gate::Rz(0.3), Gate::T, Gate::X, Gate::Cx] {
        for path in [Path::Serial, Path::OneThread, Path::DefaultPool] {
            let gates = rate(&ctx, gate, &all, path);
            if matches!(path, Path::Serial) {
                total = (total.0 + 1.0 / gates, total.1 + 1);
            }
            println!(
                "{:>4} {:<28} {:>10.1} gates/s {:>8.2} G amplitudes/s",
                gate.name(),
                path.label(),
                gates,
                gates * (1u64 << QUBITS) as f64 / 1e9
            );
        }
    }
    println!(
        "serial, all five kernels in equal numbers: {:.1} gates/s",
        total.1 as f64 / total.0
    );
    println!("h by target, serial path:");
    for target in [0, 1, 2, 5, 12, QUBITS - 1] {
        let gates = rate(&ctx, Gate::H, &[target], Path::Serial);
        println!("  target {target:>2} {gates:>10.1} gates/s");
    }
}
