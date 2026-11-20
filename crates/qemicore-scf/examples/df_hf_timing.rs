//! Wall time and energy of one density-fitted closed-shell Hartree–Fock run,
//! for profiling the fitted Fock route without building the whole workspace.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p qemicore-scf --example df_hf_timing \
//!     [-- path/to/molecule.xyz [basis] [auxiliary]]
//! ```
//!
//! Defaults: anti-ethanol (the `tools/perf-bench` geometry) in cc-pVDZ over
//! def2-universal-JKFIT, the driver's default settings with the stability
//! analysis off. This is `qemicore_scf::rhf::run`, not the job a `qemicore
//! run` input resolves to (which adds its own warm-up and guess), so the
//! iteration count and the seconds are this driver's; the energy is printed to
//! every digit so two builds can be compared.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::rhf;
use qemicore_scf::stability::{StabilityMode, StabilitySettings};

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
    // Leaked once: the fitted Fock build names its auxiliary set by a static
    // string, and this process ends when the run does.
    let auxiliary: &'static str = Box::leak(
        args.get(2)
            .map_or("def2-universal-JKFIT", String::as_str)
            .to_owned()
            .into_boxed_str(),
    );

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
    println!("{} functions", basis.n_functions());

    let settings = ScfSettings {
        fock: FockBuild::DensityFitted { auxiliary },
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    let start = Instant::now();
    let result = rhf::run(&Ctx::new(), &molecule, &basis, &MdEngine::new(), settings).expect("rhf");
    println!(
        "E = {:.13} Eh ({:016x})   {} iterations   {:.3} s",
        result.energy_total,
        result.energy_total.to_bits(),
        result.iterations,
        start.elapsed().as_secs_f64()
    );
}
