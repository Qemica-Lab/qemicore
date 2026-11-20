//! Single-thread throughput of [`qemicore_tensor::gemm::gemm`], in GFLOP/s
//! (`2·m·n·k / seconds`, best of several repetitions).
//!
//! Run with `cargo run --release -p qemicore-tensor --example gemm_throughput`.
//! Uses only the standard library and this crate.

use std::time::Instant;

use qemicore_tensor::gemm::{MatMut, MatRef, Mode, Op, Order, gemm};

fn main() {
    // (label, m, n, k, op_a): square sizes, the DFT grid case (points x basis
    // times basis x basis) and the Φᵀ·W case (A stored as the 1e5 x 72 Φ).
    let cases = [
        ("square 64", 64, 64, 64, Op::N),
        ("square 128", 128, 128, 128, Op::N),
        ("square 256", 256, 256, 256, Op::N),
        ("square 512", 512, 512, 512, Op::N),
        ("grid 100000x72x72", 100_000, 72, 72, Op::N),
        ("PhiT.W 72x72x100000", 72, 72, 100_000, Op::T),
    ];
    for (label, m, n, k, op_a) in cases {
        let (ar, ac) = if op_a == Op::N { (m, k) } else { (k, m) };
        let a: Vec<f64> = (0..ar * ac)
            .map(|i| f64::from(u32::try_from(i % 97).unwrap_or(0)) * 0.01 - 0.3)
            .collect();
        let b: Vec<f64> = (0..k * n)
            .map(|i| f64::from(u32::try_from(i % 89).unwrap_or(0)) * 0.01 - 0.4)
            .collect();
        let mut c = vec![0.0; m * n];
        let flops = 2.0 * (m * n * k) as f64;
        let reps = 3 + (2_000_000_000 / (m * n * k)).min(200);
        print!("{label:>22}");
        for order in [Order::Serial, Order::Fused] {
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let t = Instant::now();
                gemm(
                    order,
                    Mode::Overwrite,
                    op_a,
                    MatRef::new(&a, ar, ac, ac).expect("a"),
                    Op::N,
                    MatRef::new(&b, k, n, n).expect("b"),
                    MatMut::new(&mut c, m, n, n).expect("c"),
                )
                .expect("gemm");
                best = best.min(t.elapsed().as_secs_f64());
            }
            print!("  {order:?}: {:6.2} GFLOP/s", flops / best / 1e9);
        }
        println!("  (c[0] = {:.3e})", c[0]);
    }
}
