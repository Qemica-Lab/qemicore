//! Periodic MP2 against two independent references.
//!
//! The molecular limit: one molecule in a growing cubic cell at Γ against the
//! density-fitted MP2 energy assembled here from the molecular code's own fit
//! (`qemicore_ints::df::fit`) and its own RHF orbitals, with the same
//! auxiliary set. The periodic integrals differ from the molecular ones by
//! the interaction of transition dipoles with their images, an `L⁻³` term, so
//! the two cell sizes are extrapolated on that law.
//!
//! The folding identity: the correlation energy per cell on a k-mesh equals
//! that of the supercell at Γ, which tests the momentum bookkeeping.

mod common;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::{Cell, KPoints, Settings, fitting, mp2, overlap, rhf};
use qemicore_ints::{MdEngine, df};
use qemicore_scf::driver::{FockBuild, ScfSettings};

/// Density-fitted MP2 of the isolated molecule, from the molecular code.
fn molecular_mp2(atoms: &[(u32, [f64; 3])], basis: &str) -> f64 {
    let ctx = Ctx::new();
    let mol = molecule(atoms);
    let orbital = BasisSet::build(basis, &mol).expect("basis");
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let settings = ScfSettings {
        convergence: 1e-10,
        fock: FockBuild::DensityFitted { auxiliary: JKFIT },
        ..ScfSettings::default()
    };
    let scf =
        qemicore_scf::rhf::run(&ctx, &mol, &orbital, &MdEngine::new(), settings).expect("RHF");
    let fit = df::fit(&ctx, &orbital, &auxiliary).expect("fit");
    let (n, nocc) = (fit.nbf, scf.n_occupied);
    let nvirt = n - nocc;
    // (ia|P)
    let mut ov = vec![0.0; fit.naux * nocc * nvirt];
    for p in 0..fit.naux {
        for i in 0..nocc {
            for a in 0..nvirt {
                let mut acc = 0.0;
                for mu in 0..n {
                    for nu in 0..n {
                        acc += scf.coefficients.get(mu, i)
                            * fit.b[p * n * n + mu * n + nu]
                            * scf.coefficients.get(nu, nocc + a);
                    }
                }
                ov[(p * nocc + i) * nvirt + a] = acc;
            }
        }
    }
    let integral = |i: usize, a: usize, j: usize, b: usize| -> f64 {
        (0..fit.naux)
            .map(|p| ov[(p * nocc + i) * nvirt + a] * ov[(p * nocc + j) * nvirt + b])
            .sum()
    };
    let e = &scf.orbital_energies;
    let mut energy = 0.0;
    for i in 0..nocc {
        for j in 0..nocc {
            for a in 0..nvirt {
                for b in 0..nvirt {
                    let v = integral(i, a, j, b);
                    energy += v * (2.0 * v - integral(i, b, j, a))
                        / (e[i] + e[j] - e[nocc + a] - e[nocc + b]);
                }
            }
        }
    }
    energy
}

fn periodic_mp2(
    vectors: [[f64; 3]; 3],
    atoms: &[(u32, [f64; 3])],
    divisions: [u32; 3],
    basis: &str,
    settings: &Settings,
) -> f64 {
    let ctx = Ctx::new();
    let crystal = crystal(vectors, atoms);
    let cell = Cell::new(&ctx, &crystal, 0, basis, JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh(divisions)).expect("mesh");
    let one = overlap::run(&ctx, &cell, &kpoints, settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, settings).expect("fit");
    let reference = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, settings).expect("RHF");
    let result = mp2::run(&ctx, &kpoints, &fitted, &reference).expect("MP2");
    assert!(
        (result.energy_total - reference.energy_total - result.energy_correlation).abs() < 1e-14
    );
    result.energy_correlation
}

#[test]
fn the_correlation_energy_approaches_the_molecular_one() {
    let atoms = [
        (8, [5.0, 5.2, 5.4]),
        (1, [5.0, 6.63, 6.51]),
        (1, [5.0, 3.77, 6.51]),
    ];
    let reference = molecular_mp2(&atoms, "STO-3G");
    let settings = Settings {
        eta: 0.1,
        convergence: 1e-9,
        ..Settings::default()
    };
    let at = |l: f64| periodic_mp2(cube(l), &atoms, [1, 1, 1], "STO-3G", &settings);
    let edges = [12.0_f64, 16.0, 20.0];
    let excess: Vec<f64> = edges.iter().map(|&l| at(l) - reference).collect();
    for (l, d) in edges.iter().zip(&excess) {
        println!(
            "water MP2: L {l:4.0}  E₂ − E₂(molecule) {d:+.3e}  × L³ {:+.4}",
            d * l.powi(3)
        );
    }
    // Remove a·L⁻³ + b·L⁻⁵ through the two largest cells: what is left at
    // every size is the periodic limit minus the molecular energy.
    let (x1, x2) = (edges[1].powi(-3), edges[2].powi(-3));
    let (y1, y2) = (edges[1].powi(-5), edges[2].powi(-5));
    let leading = (excess[2] * x1 - excess[1] * x2) / (x1 - x2);
    let two_term = {
        // E(L) = c + a x + b y on three points, solved for c.
        let (x0, y0) = (edges[0].powi(-3), edges[0].powi(-5));
        let det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        let a = ((excess[1] - excess[0]) * (y2 - y0) - (excess[2] - excess[0]) * (y1 - y0)) / det;
        let b = ((x1 - x0) * (excess[2] - excess[0]) - (x2 - x0) * (excess[1] - excess[0])) / det;
        excess[0] - a * x0 - b * y0
    };
    println!(
        "water MP2: molecular {reference:.9}; limit on L⁻³ alone {leading:+.2e}, with L⁻⁵ {two_term:+.2e}"
    );
    assert!(reference < -0.01, "no correlation energy to compare");
    assert!(excess[0].abs() > excess[1].abs() && excess[1].abs() > excess[2].abs());
    // L⁻³: the excess times L³ is nearly constant between the two largest cells.
    let ratio = excess[2] * edges[2].powi(3) / (excess[1] * edges[1].powi(3));
    assert!(
        (ratio - 1.0).abs() < 0.1,
        "not an inverse-volume law: {ratio}"
    );
    assert!(leading.abs() < 3e-5, "L⁻³ extrapolation: {leading:e}");
    assert!(
        two_term.abs() < 5e-6,
        "two-term extrapolation: {two_term:e}"
    );
}

#[test]
fn the_correlation_energy_folds_from_a_mesh_to_its_supercell() {
    let settings = Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    };
    // Three cells: the mesh has k-points that are not their own time reverse.
    let n = [1, 3, 1];
    let folded = periodic_mp2(SKEW, &h2_he(), n, "6-31G", &settings);
    let (vectors, atoms) = replicate(SKEW, &h2_he(), n);
    let unfolded = periodic_mp2(vectors, &atoms, [1, 1, 1], "6-31G", &settings) / 3.0;
    println!(
        "{n:?}: mesh {folded:.10}, supercell {unfolded:.10}, difference {:+.2e}",
        folded - unfolded
    );
    assert!(folded < -1e-3, "no correlation energy to compare");
    assert!((folded - unfolded).abs() < 1e-11);
}

#[test]
fn an_unconverged_reference_is_refused() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "6-31G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let settings = Settings {
        max_iterations: 1,
        ..Settings::default()
    };
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("state");
    assert!(!state.converged);
    let error = mp2::run(&ctx, &kpoints, &fitted, &state).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("not converged"), "{error}");
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let converged =
        rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &Settings::default()).expect("RHF");
    assert_eq!(
        mp2::run(&cancelled, &kpoints, &fitted, &converged)
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
}
