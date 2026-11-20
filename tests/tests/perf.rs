//! A cheap performance harness, run on demand rather than in CI.
//!
//! ```sh
//! cargo test --release -p qemicore-tests --test perf -- --ignored --nocapture
//! ```
//!
//! Kept in the tree because the integral engine's cost profile is not obvious
//! and guessing it led to optimizing the wrong thing once already: the Fock
//! build looked like the bottleneck until this said otherwise, and integral
//! generation was 82% of runtime.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};

const A: f64 = 1.889_726_124_625_770_2;

/// A chain of CH2 units — chemically odd, but it grows the basis smoothly and
/// puts p functions on every heavy centre.
fn chain(n: usize) -> Vec<(&'static str, [f64; 3])> {
    let mut atoms = Vec::with_capacity(3 * n);
    for i in 0..n {
        let z = 1.4 * i as f64 * A;
        atoms.push(("C", [0.0, 0.0, z]));
        atoms.push(("H", [A, 0.0, z]));
        atoms.push(("H", [-A, 0.0, z]));
    }
    atoms
}

#[test]
#[ignore = "performance harness; run explicitly with --ignored --release"]
fn integral_and_scf_cost_profile() {
    println!(
        "{:>4} {:>5} {:>10} {:>10} {:>12} {:>7}",
        "nC", "nbf", "1e (ms)", "eri (ms)", "scf+eri(ms)", "iters"
    );
    for n in [1usize, 2, 3, 4, 6, 8] {
        let mol = Molecule::new(
            chain(n)
                .iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let (ctx, engine) = (Ctx::new(), MdEngine::new());

        let t = Instant::now();
        for op in [
            OneElectronOperator::Overlap,
            OneElectronOperator::Kinetic,
            OneElectronOperator::NuclearAttraction,
        ] {
            engine
                .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
                .expect("1e");
        }
        let one_electron = t.elapsed();

        let t = Instant::now();
        let _ = engine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let eri = t.elapsed();

        let t = Instant::now();
        let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default());
        let scf_time = t.elapsed();

        println!(
            "{:>4} {:>5} {:>10.1} {:>10.1} {:>12.1} {:>7}",
            n,
            basis.n_functions(),
            one_electron.as_secs_f64() * 1e3,
            eri.as_secs_f64() * 1e3,
            scf_time.as_secs_f64() * 1e3,
            scf.map_or_else(|_| "n/c".to_string(), |r| r.iterations.to_string()),
        );
    }
}
