//! Wall time of the density-fitted route's stages for one molecule: the
//! metric, the three-centre integrals, the metric's inverse root, the whole
//! fit, and one Coulomb and one exchange build from the fitted tensor.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example df_timing \
//!     [-- path/to/molecule.xyz [basis] [auxiliary] [occupied] [repeats] [stages]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ over
//! def2-universal-JKFIT, 13 occupied orbitals, three repeats of J and K.
//! `stages` is `all` (default) or `fit`: `fit` runs the fit alone, so that the
//! process's peak resident memory (`/usr/bin/time -l`) is the fit's own.
//!
//! The orbitals are a fixed pseudo-random matrix: the cost of a build does
//! not depend on their values, and the printed hashes then compare two builds
//! of this example bit for bit.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{df, rij};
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

fn hash(values: &[f64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        (h ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The molecule of an xyz body in Angstrom: every line of a symbol and three
/// coordinates, neutral singlet.
fn molecule(xyz: &str) -> Molecule {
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
    Molecule::new(atoms, 0, 1).expect("molecule")
}

/// A fixed pseudo-random coefficient matrix and the closed-shell density its
/// first `occupied` columns build.
fn orbitals(n: usize, occupied: usize) -> (Matrix<f64>, Matrix<f64>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut c = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            c.set(i, j, next() / (n as f64).sqrt());
        }
    }
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = 0.0;
            for k in 0..occupied {
                acc += c.get(mu, k) * c.get(nu, k);
            }
            density.set(mu, nu, 2.0 * acc);
        }
    }
    (c, density)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let xyz = args.first().map_or_else(
        || ETHANOL.to_owned(),
        |path| std::fs::read_to_string(path).expect("read xyz"),
    );
    let basis_name = args.get(1).map_or("cc-pVDZ", String::as_str);
    let aux_name = args.get(2).map_or("def2-universal-jkfit", String::as_str);
    let occupied: usize = args.get(3).map_or(13, |r| r.parse().expect("occupied"));
    let repeats: usize = args.get(4).map_or(3, |r| r.parse().expect("repeats"));
    let fit_only = match args.get(5).map_or("all", String::as_str) {
        "all" => false,
        "fit" => true,
        other => panic!("stages {other:?}: all or fit"),
    };

    let molecule = molecule(&xyz);
    let basis = BasisSet::build(basis_name, &molecule).expect("basis");
    let auxiliary = BasisSet::build(aux_name, &molecule).expect("auxiliary");
    let n = basis.n_functions();
    println!(
        "{n} functions in {} shells; {} auxiliary functions in {} shells",
        basis.n_shells(),
        auxiliary.n_functions(),
        auxiliary.n_shells()
    );
    let ctx = Ctx::new();

    let start = Instant::now();
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    println!(
        "fit               {:8.3} s   naux {} of {}   hash {:016x}",
        start.elapsed().as_secs_f64(),
        fitted.naux,
        fitted.naux_offered,
        hash(&fitted.b)
    );
    if fit_only {
        return;
    }

    let start = Instant::now();
    let raw = df::three_centre(&ctx, &basis, &auxiliary).expect("three-centre");
    println!(
        "  metric + (ij|P) {:8.3} s   hash {:016x}",
        start.elapsed().as_secs_f64(),
        hash(&raw.three)
    );
    let start = Instant::now();
    let root = df::inverse_root(&ctx, &raw.metric).expect("root");
    println!(
        "  inverse root    {:8.3} s   kept {}",
        start.elapsed().as_secs_f64(),
        root.cols()
    );
    drop(raw);

    let (c, density) = orbitals(n, occupied);

    for _ in 0..repeats {
        let start = Instant::now();
        let j = rij::coulomb(&ctx, &density, &fitted).expect("J");
        let tj = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let k = rij::exchange_from_orbitals(&ctx, &c, occupied, 2.0, &fitted).expect("K");
        let tk = start.elapsed().as_secs_f64();
        println!(
            "J {tj:8.4} s  hash {:016x}    K {tk:8.4} s  hash {:016x}",
            hash(j.as_slice()),
            hash(k.as_slice())
        );
    }
    let start = Instant::now();
    let k = rij::exchange_symmetric(&ctx, &density, &fitted).expect("K");
    println!(
        "K (eigen path) {:8.4} s  hash {:016x}",
        start.elapsed().as_secs_f64(),
        hash(k.as_slice())
    );
}
