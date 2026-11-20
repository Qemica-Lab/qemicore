//! The fitted Coulomb build with and without the stored three-index tensor:
//! wall time of the set-up and of one build each way, and how far the two
//! matrices are apart.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example split_rij_timing \
//!     [-- path/to/molecule.xyz [basis] [auxiliary] [occupied] [repeats] [route]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ over
//! def2-universal-JKFIT, 13 occupied orbitals, three repeats. `route` is
//! `both` (default; prints the comparison), `stored` or `split`: one route
//! alone, so that the process's peak resident memory (`/usr/bin/time -l`) is
//! that route's own.
//!
//! The density is that of `occupied` orthonormal orbitals taken from the
//! overlap matrix's orthogonaliser: the right electron count and magnitude
//! without an SCF, and the cost of a build does not depend on its values.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::rij::split::SplitRij;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, df, rij};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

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

/// A closed-shell density of `occupied` orthonormal orbitals: the
/// `occupied` smoothest columns of the canonical orthogonaliser `S^{-1/2}`
/// (largest overlap eigenvalues), each doubly occupied. Not a converged
/// density, but one of the right electron count and magnitude, so the Coulomb
/// energy printed is on the scale of a real one.
fn density(ctx: &Ctx, basis: &BasisSet, molecule: &Molecule, occupied: usize) -> Matrix<f64> {
    let overlap = MdEngine::new()
        .one_electron(
            ctx,
            molecule,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let x = linalg::sqrt_inv_sym(ctx, &overlap, 1e-10).expect("orthogonaliser");
    let n = basis.n_functions();
    assert!(occupied <= x.cols(), "more orbitals than functions");
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = 0.0;
            for k in x.cols() - occupied..x.cols() {
                acc += x.get(mu, k) * x.get(nu, k);
            }
            density.set(mu, nu, 2.0 * acc);
        }
    }
    density
}

/// `½ tr(D J)`.
fn energy(d: &Matrix<f64>, j: &Matrix<f64>) -> f64 {
    0.5 * d
        .as_slice()
        .iter()
        .zip(j.as_slice())
        .map(|(a, b)| a * b)
        .sum::<f64>()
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
    let (stored, split) = match args.get(5).map_or("both", String::as_str) {
        "both" => (true, true),
        "stored" => (true, false),
        "split" => (false, true),
        other => panic!("route {other:?}: both, stored or split"),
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
    let d = density(&ctx, &basis, &molecule, occupied);

    let mut reference = None;
    if stored {
        let start = Instant::now();
        let fitted = df::fit_packed(&ctx, &basis, &auxiliary).expect("fit");
        println!(
            "stored: packed fit {:8.3} s   naux {} of {}   tensor {:.1} MB",
            start.elapsed().as_secs_f64(),
            fitted.naux,
            fitted.naux_offered,
            (fitted.b.len() * 8) as f64 / 1e6
        );
        for _ in 0..repeats {
            let start = Instant::now();
            let j = rij::coulomb_packed(&ctx, &d, &fitted).expect("J");
            println!(
                "stored: J          {:8.4} s   hash {:016x}",
                start.elapsed().as_secs_f64(),
                hash(j.as_slice())
            );
            reference = Some(j);
        }
    }
    if split {
        let start = Instant::now();
        let handle = SplitRij::new(&ctx, &basis, &auxiliary).expect("handle");
        println!(
            "split:  set-up     {:8.3} s   naux {} of {}   {:?}   held {:.2} MB",
            start.elapsed().as_secs_f64(),
            handle.naux(),
            handle.naux_offered(),
            handle.metric_solve(),
            handle.bytes() as f64 / 1e6
        );
        let mut direct = None;
        for _ in 0..repeats {
            let start = Instant::now();
            let gamma = handle.fitting_vector(&ctx, &d).expect("gamma");
            let t_gamma = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let c = handle.solve(&gamma).expect("solve");
            let t_solve = start.elapsed().as_secs_f64();
            let start = Instant::now();
            let j = handle.coulomb_of_coefficients(&ctx, &c).expect("J");
            let t_back = start.elapsed().as_secs_f64();
            println!(
                "split:  J          {:8.4} s   (γ {t_gamma:.4}, solve {t_solve:.4}, back {t_back:.4})   hash {:016x}",
                t_gamma + t_solve + t_back,
                hash(j.as_slice())
            );
            direct = Some(j);
        }
        if let (Some(reference), Some(direct)) = (&reference, &direct) {
            let worst = reference
                .as_slice()
                .iter()
                .zip(direct.as_slice())
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            let (e_stored, e_split) = (energy(&d, reference), energy(&d, direct));
            println!(
                "max |J_stored - J_split| {worst:.3e} on max |J| {:.3e}",
                reference.max_abs()
            );
            println!(
                "Coulomb energy {e_stored:.12} stored, {e_split:.12} split, difference {:.3e} Eh",
                e_split - e_stored
            );
        }
    }
}
