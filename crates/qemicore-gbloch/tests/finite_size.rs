//! The two-mesh `1/N_k` extrapolation against another periodic code.
//!
//! An H₂ molecule in a 6-bohr cubic cell, STO-3G over the JK fitting set, on
//! 2×2×2 and 3×3×3 meshes: Hartree–Fock and MP2 per cell against PySCF's
//! k-point RHF and MP2 with Gaussian density fitting over the same set and
//! the same Madelung treatment of the exchange divergence, and the limit
//! extrapolated from those two meshes against the one PySCF's 4×4×4 and
//! 5×5×5 meshes extrapolate to on the same law.
//!
//! The reference numbers are one-time output of PySCF 2.13.0, recorded with
//! the script that made them in `tests/fixtures/gaussian-finite-size/` of
//! the workspace. No test runs Python.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::finite_size::{self, MeshEnergy};
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};

/// PySCF: `(divisions, E_HF, E_corr, E_SS, E_OS)` per cell, in Hartree.
const PYSCF: [(u32, f64, f64, f64, f64); 4] = [
    (
        2,
        -1.120_381_827_1,
        -0.013_155_444_0,
        -0.000_158_386_428_659_537_88,
        -0.012_997_057_602_002_79,
    ),
    (
        3,
        -1.117_712_111_4,
        -0.013_266_121_6,
        -0.000_109_806_837_606_742_62,
        -0.013_156_314_769_891_21,
    ),
    (
        4,
        -1.116_666_999_0,
        -0.013_313_361_7,
        -9.736_005_523_488_397e-5,
        -0.013_216_001_600_225_591,
    ),
    (
        5,
        -1.116_312_673_2,
        -0.013_329_986_3,
        -9.377_519_729_602_681e-5,
        -0.013_236_211_145_942_292,
    ),
];

fn at(n: u32, energy: f64) -> MeshEnergy {
    MeshEnergy {
        divisions: [n; 3],
        energy,
    }
}

#[test]
fn two_meshes_extrapolate_towards_the_limit_of_finer_ones() {
    let ctx = Ctx::new();
    let atoms = [(1, [1.5, 1.5, 1.5]), (1, [1.5, 1.5, 2.9])];
    let crystal = crystal(cube(6.0), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let settings = Settings {
        convergence: 1e-9,
        ..Settings::default()
    };
    let mut found = Vec::new();
    for &(n, hf, corr, same, opposite) in &PYSCF[..2] {
        let kpoints = KPoints::new(&ctx, &cell, mesh([n; 3])).expect("mesh");
        let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
        let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
        let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
        let result = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");
        println!(
            "{n}x{n}x{n}: HF {:.10} (PySCF {:+.2e}), E2 {:.10} ({:+.2e}), SS {:.10} ({:+.2e}), OS {:.10} ({:+.2e})",
            state.energy_total,
            state.energy_total - hf,
            result.energy_correlation,
            result.energy_correlation - corr,
            result.same_spin,
            result.same_spin - same,
            result.opposite_spin,
            result.opposite_spin - opposite,
        );
        // The same crystal, bases, fit and divergence treatment in two
        // programs, whose lattice sums are organised differently and whose
        // mean fields are converged separately. Measured: 9e-10 Hartree at
        // most on the Hartree-Fock energy and 3e-11 on the correlation
        // energy and its components.
        assert!((state.energy_total - hf).abs() < 1e-8, "HF at {n}");
        assert!((result.energy_correlation - corr).abs() < 1e-9, "E2 at {n}");
        assert!((result.same_spin - same).abs() < 1e-9, "E_SS at {n}");
        assert!(
            (result.opposite_spin - opposite).abs() < 1e-9,
            "E_OS at {n}"
        );
        found.push((n, state.energy_total, result.energy_correlation));
    }
    let [(n1, hf1, corr1), (n2, hf2, corr2)] = found[..] else {
        panic!("two meshes");
    };
    for (name, coarse, fine, column) in [("HF", hf1, hf2, 0_usize), ("E2", corr1, corr2, 1)] {
        let pick = |row: &(u32, f64, f64, f64, f64)| if column == 0 { row.1 } else { row.2 };
        let ours = finite_size::run(at(n1, coarse), at(n2, fine)).expect("extrapolation");
        // The limit of the two finest reference meshes, on the same law.
        let reference = finite_size::run(at(4, pick(&PYSCF[2])), at(5, pick(&PYSCF[3])))
            .expect("reference extrapolation");
        let before = (fine - reference.limit).abs();
        let after = (ours.limit - reference.limit).abs();
        println!(
            "{name}: 3x3x3 {fine:.8}, extrapolated {:.8} ± {:.1e}, PySCF 4,5 limit {:.8} ± {:.1e}: error {before:.2e} -> {after:.2e}",
            ours.limit, ours.uncertainty, reference.limit, reference.uncertainty
        );
        // The extrapolation moves towards the limit, lands closer to it than
        // the finer mesh was, and its step covers what is left.
        assert!(after < 0.6 * before, "{name}: {before:e} -> {after:e}");
        assert!(
            after < ours.uncertainty,
            "{name}: step {:e}",
            ours.uncertainty
        );
        assert!(reference.uncertainty < 0.5 * ours.uncertainty);
    }
}
