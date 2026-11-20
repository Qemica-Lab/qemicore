//! Wall time of the packed two-electron array with the default kernel and
//! with the opt-in matrix-form kernel (`EriKernel::Matrix`), their largest
//! difference, and a serial per-angular-class breakdown of both.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-ints --example eri_kernel_timing \
//!     [-- path/to/molecule.xyz [basis] [repeats] [profile|noprofile]]
//! ```
//!
//! Defaults: water in cc-pVDZ, three repeats (the best is reported), with
//! the class profile. The geometries of `tools/perf-bench/inputs` are the
//! ones the recorded figures use.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{EriKernel, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};

const WATER: &str = "O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let xyz = args.first().map_or_else(
        || WATER.to_owned(),
        |path| std::fs::read_to_string(path).expect("read xyz"),
    );
    let basis_name = args.get(1).map_or("cc-pVDZ", String::as_str);
    let repeats: usize = args.get(2).map_or(3, |r| r.parse().expect("repeats"));
    let profile = args.get(3).is_none_or(|p| p == "profile");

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
        "{} functions, {} shells, {} threads",
        basis.n_functions(),
        basis.n_shells(),
        rayon::current_num_threads()
    );

    let ctx = Ctx::new();
    let mut arrays = Vec::new();
    for kernel in [EriKernel::Scalar, EriKernel::Matrix] {
        let mut best = f64::INFINITY;
        let mut values = Vec::new();
        for _ in 0..repeats {
            let start = Instant::now();
            let eri = MdEngine::eri_packed_kernel(&ctx, &basis, Screening::default(), kernel)
                .expect("eri");
            best = best.min(start.elapsed().as_secs_f64());
            values = eri.values().to_vec();
        }
        let hash = values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
            (h ^ v.to_bits()).wrapping_mul(0x0100_0000_01b3)
        });
        println!("eri_packed {kernel:?}: {best:.4} s  bits {hash:016x}");
        arrays.push(values);
    }
    let (mut worst, mut relative) = (0.0_f64, 0.0_f64);
    for (&old, &new) in arrays[0].iter().zip(&arrays[1]) {
        let d = (old - new).abs();
        worst = worst.max(d);
        if d > 1e-12 {
            relative = relative.max(d / old.abs());
        }
    }
    println!("max |Δ| = {worst:.3e}; largest relative Δ among |Δ| > 1e-12: {relative:.3e}");
    drop(arrays);

    if !profile {
        return;
    }
    let (setup_old, old) =
        MdEngine::eri_class_profile(&ctx, &basis, Screening::default(), EriKernel::Scalar)
            .expect("profile");
    let (setup_new, new) =
        MdEngine::eri_class_profile(&ctx, &basis, Screening::default(), EriKernel::Matrix)
            .expect("profile");
    println!(
        "serial kernel time by class (planning: default {setup_old:.3} s, matrix {setup_new:.3} s)"
    );
    println!("class        family q.   shell q.    prim. q.   default s   matrix s   ratio");
    let letters = ['s', 'p', 'd', 'f', 'g', 'h', 'i'];
    let (mut total_old, mut total_new) = (0.0, 0.0);
    for (o, n) in old.iter().zip(&new) {
        assert_eq!(o.class, n.class);
        let l = o.class.map(|l| letters[l as usize]);
        println!(
            "({}{}|{}{})    {:>10} {:>10} {:>11}   {:>9.4}  {:>9.4}  {:>6.2}",
            l[0],
            l[1],
            l[2],
            l[3],
            o.family_quartets,
            o.shell_quartets,
            o.primitive_quartets,
            o.seconds,
            n.seconds,
            o.seconds / n.seconds
        );
        total_old += o.seconds;
        total_new += n.seconds;
    }
    println!(
        "total                                           {total_old:>9.4}  {total_new:>9.4}  {:>6.2}",
        total_old / total_new
    );
}
