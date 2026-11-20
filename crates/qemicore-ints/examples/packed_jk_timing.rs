//! The packed two-electron path against the dense one on a real molecule:
//! build time of each array, whether unpacking the packed values gives the
//! dense array to the bit, and the time of one Coulomb-and-exchange build
//! from each.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example packed_jk_timing \
//!     [-- basis [repeats]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ, five
//! repeats of each J/K build. Holds both arrays at once (about 250 MB at the
//! default size), which is why this is an example and not a test.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::packed::contract;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, two_electron};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

const ETHANOL: [(&str, [f64; 3]); 9] = [
    ("C", [1.1879, -0.3829, 0.0]),
    ("C", [0.0, 0.5526, 0.0]),
    ("O", [-1.1867, -0.2472, 0.0]),
    ("H", [-1.9237, 0.3850, 0.0]),
    ("H", [2.0985, 0.2306, 0.0]),
    ("H", [1.1184, -1.0093, 0.8869]),
    ("H", [1.1184, -1.0093, -0.8869]),
    ("H", [0.0603, 1.1918, 0.8783]),
    ("H", [0.0603, 1.1918, -0.8783]),
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let basis_name = args.first().map_or("cc-pVDZ", String::as_str);
    let repeats: usize = args.get(1).map_or(5, |r| r.parse().expect("repeats"));
    let atoms = ETHANOL
        .iter()
        .map(|(s, [x, y, z])| Atom::new(s, Point::angstrom(*x, *y, *z)).expect("atom"))
        .collect();
    let molecule = Molecule::new(atoms, 0, 1).expect("molecule");
    let basis = BasisSet::build(basis_name, &molecule).expect("basis");
    let n = basis.n_functions();
    println!("{n} functions, {} shells", basis.n_shells());
    let ctx = Ctx::new();
    let engine = MdEngine::new();

    let start = Instant::now();
    let packed = engine
        .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("packed")
        .expect("native");
    println!("eri_packed {:.4} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let dense = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("dense");
    println!("eri_dense  {:.4} s", start.elapsed().as_secs_f64());
    let start = Instant::now();
    let same = packed
        .full()
        .iter()
        .zip(&dense)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    println!(
        "unpack {:.4} s, bitwise equal to eri_dense: {same}",
        start.elapsed().as_secs_f64()
    );
    let packed = qemicore_ints::PackedEri::from_values(n, packed.values().to_vec()).expect("wrap");

    let mut density = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = ((i * 31 + j * 17) as f64 * 0.37).sin() * 0.1;
            density.set(i, j, v);
            density.set(j, i, v);
        }
    }
    let time = |label: &str, f: &dyn Fn() -> Matrix<f64>| {
        let mut best = f64::INFINITY;
        let mut last = Matrix::zeros(1, 1);
        for _ in 0..repeats {
            let start = Instant::now();
            last = f();
            best = best.min(start.elapsed().as_secs_f64());
        }
        println!("{label:<24} best {:.2} ms", best * 1e3);
        last
    };
    let g_dense = time("dense build_g", &|| {
        two_electron::build_g(&ctx, &density, &dense).expect("g")
    });
    time("dense build_jk", &|| {
        two_electron::build_jk(&ctx, &density, &dense)
            .expect("jk")
            .1
    });
    let g_packed = time("packed build_g (J, K)", &|| {
        contract::build_g(&ctx, &density, &packed).expect("g")
    });
    time("packed build_j", &|| {
        contract::build_j(&ctx, &density, &packed).expect("j")
    });
    let scale = g_dense.max_abs();
    let worst = g_dense
        .as_slice()
        .iter()
        .zip(g_packed.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("max |G_dense - G_packed| / max |G| = {:.2e}", worst / scale);
}
