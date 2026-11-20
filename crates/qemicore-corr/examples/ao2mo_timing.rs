//! Wall-clock timing of the full AO-to-MO transformation on water.
//!
//! ```text
//! cargo run --release -p qemicore-corr --example ao2mo_timing -- [basis] [repeats]
//! ```
//!
//! `basis` defaults to `cc-pVTZ` and `repeats` to 5. The orbitals are the
//! converged RHF ones, all of them, so the transformation is the one an
//! active-space Hamiltonian, a CASSCF macro-iteration or a coupled-cluster
//! calculation starts with. Three coefficient blocks are timed: every
//! orbital, the valence-and-virtual block with the 1s core dropped, and a
//! six-orbital active window.
//!
//! Each line carries a hash of the bit patterns of every transformed
//! integral, so two builds can be compared to the last place: a change of
//! kernel inside [`qemicore_corr::ao2mo::full`] must leave it alone. Set
//! `RAYON_NUM_THREADS` to pin the pool.

#![allow(
    clippy::print_stdout,
    reason = "a timing harness reports on standard output"
)]

use std::time::Instant;

#[path = "../tests/factorized_support/mod.rs"]
mod closed;

use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo;
use qemicore_tensor::dense::Matrix;

/// FNV-1a over the bit patterns, in storage order.
fn fingerprint(values: &[f64]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Columns `first..first + count` of `coefficients`.
fn columns(coefficients: &Matrix<f64>, first: usize, count: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(coefficients.rows(), count);
    for mu in 0..coefficients.rows() {
        for p in 0..count {
            out.set(mu, p, coefficients.get(mu, first + p));
        }
    }
    out
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let basis = arguments.next().unwrap_or_else(|| "cc-pVTZ".into());
    let repeats: usize = arguments
        .next()
        .map_or(5, |text| text.parse().expect("repeats is a count"));
    let ctx = Ctx::new();
    let mol = closed::molecular(&ctx, &closed::molecule(&closed::water(0.0), 0), &basis);
    let (nbf, nmo) = (mol.nbf(), mol.nmo());
    println!(
        "water/{basis}: {nbf} basis functions, {nmo} orbitals, {} threads",
        rayon::current_num_threads()
    );

    let active_first = mol.occupied.saturating_sub(3);
    let blocks = [
        ("all", columns(&mol.coefficients, 0, nmo)),
        ("frozen-core", columns(&mol.coefficients, 1, nmo - 1)),
        (
            "active-6",
            columns(&mol.coefficients, active_first, 6.min(nmo - active_first)),
        ),
    ];
    for (name, block) in &blocks {
        let mut best = f64::INFINITY;
        let mut total = 0.0;
        let mut hash = 0;
        for _ in 0..repeats.max(1) {
            let start = Instant::now();
            let transformed = ao2mo::full(&ctx, &mol.eri, block).expect("transformation");
            let seconds = start.elapsed().as_secs_f64();
            best = best.min(seconds);
            total += seconds;
            hash = fingerprint(&transformed);
        }
        println!(
            "{name:<12}{:>4} orbitals  best {best:8.4} s  mean {:8.4} s  bits {hash:#018x}",
            block.cols(),
            total / repeats.max(1) as f64
        );
    }
}
