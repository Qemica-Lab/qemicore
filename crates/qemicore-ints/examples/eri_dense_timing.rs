//! Wall time of the native dense two-electron array for one molecule, for
//! profiling the integral engine without building the whole workspace.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example eri_dense_timing \
//!     [-- path/to/molecule.xyz [basis] [repeats] [dense|packed]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ, three
//! repeats, the dense array. `packed` times the 8-fold packed array the SCF
//! driver builds, which is the one to use past ~150 functions (the dense
//! array is `n⁴` doubles). Prints the time of each build and a hash of the array's bits, so a
//! change meant to keep every bit can be checked against the previous build.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};

const ETHANOL: &str = "C 1.1879 -0.3829 0.0000
C 0.0000 0.5526 0.0000
O -1.1867 -0.2472 0.0000
H -1.9237 0.3850 0.0000
H 2.0985 0.2306 0.0000
H 1.1184 -1.0093 0.8869
H 1.1184 -1.0093 -0.8869
H 0.0603 1.1918 0.8783
H 0.0603 1.1918 -0.8783";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let xyz = args.first().map_or_else(
        || ETHANOL.to_owned(),
        |path| std::fs::read_to_string(path).expect("read xyz"),
    );
    let basis_name = args.get(1).map_or("cc-pVDZ", String::as_str);
    let repeats: usize = args.get(2).map_or(3, |r| r.parse().expect("repeats"));
    let packed = match args.get(3).map_or("dense", String::as_str) {
        "dense" => false,
        "packed" => true,
        other => panic!("storage {other:?}: dense or packed"),
    };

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
    println!(
        "{} functions, {} shells",
        basis.n_functions(),
        basis.n_shells()
    );

    for _ in 0..repeats {
        let start = Instant::now();
        let engine = MdEngine::new();
        let ctx = Ctx::new();
        let (label, values) = if packed {
            let eri = engine
                .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("eri")
                .expect("the native engine has a packed path");
            ("eri_packed", eri.values().to_vec())
        } else {
            let eri = engine
                .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                .expect("eri");
            ("eri_dense", eri)
        };
        let seconds = start.elapsed().as_secs_f64();
        // FNV-1a over the bit patterns: enough to tell two arrays apart.
        let hash = values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
            (h ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3)
        });
        println!("{label} {seconds:.4} s  bits {hash:016x}");
    }
}
