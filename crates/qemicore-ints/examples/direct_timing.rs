//! Wall time of one integral-direct Coulomb-and-exchange build, with a hash
//! of the matrices' bits so a change meant to keep every bit can be checked
//! against the previous build.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example direct_timing \
//!     [-- path/to/molecule.xyz [basis] [repeats] [mode] [threshold]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ, three
//! repeats, mode `jk`. Modes: `jk` (one density, `J` and `K`), `j`, `k`,
//! `pair` (two densities in one pass, the unrestricted build), `weighted`
//! (density-weighted screening with a recorded bound, at `threshold`). The
//! density is a fixed synthetic one with a unit diagonal and off-diagonal
//! elements that decay with the index distance, so the largest element is
//! what a converged density's is to within a small factor.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::Screening;
use qemicore_ints::direct::Direct;
use qemicore_ints::screening::DensityScreening;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

const ETHANOL: &str = "C 1.1879 -0.3829 0.0000
C 0.0000 0.5526 0.0000
O -1.1867 -0.2472 0.0000
H -1.9237 0.3850 0.0000
H 2.0985 0.2306 0.0000
H 1.1184 -1.0093 0.8869
H 1.1184 -1.0093 -0.8869
H 0.0603 1.1918 0.8783
H 0.0603 1.1918 -0.8783";

fn density(n: usize, seed: usize) -> Matrix<f64> {
    let mut density = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let wave = ((i * 31 + j * 17 + seed) as f64 * 0.37).sin();
            let v = if i == j {
                1.0 + 0.2 * wave
            } else {
                0.3 * wave / (1.0 + (i - j) as f64).sqrt()
            };
            density.set(i, j, v);
            density.set(j, i, v);
        }
    }
    density
}

fn hash(matrices: &[&Matrix<f64>]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for m in matrices {
        for v in m.as_slice() {
            h = (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let xyz = args.first().map_or_else(
        || ETHANOL.to_owned(),
        |path| std::fs::read_to_string(path).expect("read xyz"),
    );
    let basis_name = args.get(1).map_or("cc-pVDZ", String::as_str);
    let repeats: usize = args.get(2).map_or(3, |r| r.parse().expect("repeats"));
    let mode = args.get(3).map_or("jk", String::as_str);
    let threshold: Option<f64> = args.get(4).map(|t| t.parse().expect("threshold"));

    let atoms = xyz
        .lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            (f.len() == 4).then(|| {
                let c: Vec<f64> = f[1..]
                    .iter()
                    .map(|v| v.parse::<f64>().expect("coordinate"))
                    .collect();
                Atom::new(f[0], Point::angstrom(c[0], c[1], c[2])).expect("atom")
            })
        })
        .collect();
    let molecule = Molecule::new(atoms, 0, 1).expect("molecule");
    let basis = BasisSet::build(basis_name, &molecule).expect("basis");
    let n = basis.n_functions();
    println!(
        "{n} functions, {} shells, {} threads, mode {mode}",
        basis.n_shells(),
        rayon::current_num_threads()
    );

    let ctx = Ctx::new();
    let start = Instant::now();
    let screening = match (mode, threshold) {
        ("weighted", _) | (_, None) => Screening::default(),
        (_, Some(threshold)) => Screening { threshold },
    };
    let mut direct = Direct::new(&ctx, &basis, screening).expect("direct");
    if mode == "weighted" {
        let mut weighted = DensityScreening::default();
        if let Some(threshold) = threshold {
            weighted.threshold = threshold;
        }
        direct = direct.with_density_screening(weighted).expect("weighted");
    }
    println!("handle {:.4} s", start.elapsed().as_secs_f64());
    let (da, db) = (density(n, 0), density(n, 5));

    for _ in 0..repeats {
        let start = Instant::now();
        let h = match mode {
            "jk" | "weighted" => {
                let (j, k) = direct.coulomb_exchange(&ctx, &da).expect("jk");
                hash(&[&j, &k])
            }
            "j" => hash(&[&direct.coulomb(&ctx, &da).expect("j")]),
            "k" => hash(&[&direct.exchange(&ctx, &da).expect("k")]),
            "pair" => {
                let (ja, ka, jb, kb) = direct.coulomb_exchange_pair(&ctx, &da, &db).expect("pair");
                hash(&[&ja, &ka, &jb, &kb])
            }
            other => panic!("mode {other:?}: jk, j, k, pair or weighted"),
        };
        println!(
            "build {:.4} s, bits hash {h:016x}",
            start.elapsed().as_secs_f64()
        );
    }
}
