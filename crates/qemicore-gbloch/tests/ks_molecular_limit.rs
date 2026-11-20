//! The molecular limit of periodic Kohn–Sham: one molecule in a large cubic
//! cell at Γ against the molecular Kohn–Sham energy of `qemicore_dft` with
//! the same functional, basis, auxiliary set and grid level.
//!
//! The finite-size law is derived in `qemicore_gbloch::rks`:
//!
//! ```text
//! E(L) = E_mol − [c (4π/3) Ω_I + (2π/3) |μ|²] / L³ + O(L⁻⁵)
//! ```
//!
//! with `c` the fraction of exact exchange. The `Ω_I` term of Hartree–Fock
//! came from the exchange kernel `1/r + (2π/3L³) r²` acting on the exchange
//! hole; a semilocal functional has no such kernel, so for a pure functional
//! only the dipole term is left and a non-polar molecule converges as `L⁻⁵`
//! (plus the overlap of the images, which is exponential). A hybrid keeps the
//! fraction `c` of the Hartree–Fock coefficient.
//!
//! The two quadratures are not the same: the molecular one uses Becke's
//! partition, the periodic one the compact partition of
//! `qemicore_gbloch::grid`, on the same radial and angular rules. Both are
//! converged to `1e-7` Hartree for H2 on the sixty-shell grid (measured
//! below), so they are not what limits the comparison.
//!
//! # What limits it: the charge of the fit residual
//!
//! A Coulomb-metric fit does not conserve charge. The fitted Hartree energy
//! is the exact one minus half the self-energy of the residual `Δ`, and in a
//! cell that self-energy is taken with the periodic kernel, so it contains
//! `−ξ q_Δ²` with `ξ = 2.837/L` and `q_Δ` the charge of the residual. Against
//! a molecular energy fitted with the same auxiliary set the periodic one is
//! therefore high by `½ ξ q_Δ²`, a term in `1/L`. It is second order in the
//! fit error and vanishes with it, but it does not vanish with the cell:
//! measured for H2 in STO-3G with def2-universal-JKFIT, `E − E_mol` is
//! `4.7e-6`, `3.3e-6`, `2.4e-6` and `1.9e-6` Hartree at 14, 18, 22 and 26
//! Bohr (`q_Δ ≈ 5e-3`), and with a near-complete auxiliary set `6.5e-7`,
//! `3.5e-7` and `4.7e-8` at 14, 18 and 22. Hartree–Fock carries half of it
//! for two electrons, which is why the Hartree–Fock tests of this crate did
//! not show it. The tight assertion below is therefore made with the
//! near-complete set against the molecular energy with exact four-centre
//! integrals, and the one with the vendored set states the larger tolerance.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::grid::GridSettings;
use qemicore_gbloch::rks::{self, KsSettings, RksResult};
use qemicore_gbloch::{Cell, KPoints, Settings};

/// The molecular reference of one functional.
struct Reference {
    name: &'static str,
    fraction: f64,
    energy: f64,
    /// `−[c (4π/3) Ω_I + (2π/3)|μ|²]`, from the molecular orbitals.
    law: f64,
    dipole_squared: f64,
}

fn reference(
    atoms: &[(u32, [f64; 3])],
    functional: Box<dyn Functional>,
    level: GridSettings,
) -> Reference {
    let (name, fraction) = (functional.name(), functional.exact_exchange());
    let scf = molecular_ks(atoms, "STO-3G", functional, level);
    let (spread, dipole_squared) = spread_and_dipole(atoms, "STO-3G", &scf);
    let law = -(fraction * 4.0 * PI / 3.0 * spread + 2.0 * PI / 3.0 * dipole_squared);
    println!(
        "molecular {name}: E {:.10}, spread {spread:.6} Bohr², |μ|² {dipole_squared:.6}, \
         coefficient {law:.6}",
        scf.energy_total
    );
    Reference {
        name,
        fraction,
        energy: scf.energy_total,
        law,
        dipole_squared,
    }
}

/// The molecule off-centre in a cube of edge `l`, for each functional, on
/// one set of lattice sums, one fit and one table of basis values.
fn periodic(
    atoms: &[(u32, [f64; 3])],
    l: f64,
    level: GridSettings,
    functionals: &[&dyn Functional],
) -> Vec<RksResult> {
    let ctx = Ctx::new();
    let shifted: Vec<(u32, [f64; 3])> = atoms
        .iter()
        .map(|&(z, r)| (z, [r[0] + 0.37 * l, r[1] + 0.41 * l, r[2] + 0.45 * l]))
        .collect();
    let crystal = crystal(cube(l), &shifted);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    let ks = KsSettings {
        grid: level,
        ..KsSettings::default()
    };
    let prepared = rks::prepare(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("prepare");
    functionals
        .iter()
        .map(|&f| rks::solve(&ctx, &cell, &kpoints, f, &prepared, &settings).expect("solve"))
        .collect()
}

/// One row of the table: `(E − E_mol, (E − E_mol) L³, E − E_mol − law/L³)`.
fn row(reference: &Reference, result: &RksResult, l: f64) -> (f64, f64, f64) {
    let d = result.state.energy_total - reference.energy;
    let rest = d - reference.law / l.powi(3);
    println!(
        "{:6} L {l:5.1}: E − E_mol {d:+.3e}  × L³ {:+.6}  after the law {rest:+.3e}  \
         (electrons on the grid {:+.1e}, {} points, {} cycles)",
        reference.name,
        d * l.powi(3),
        result.electrons_on_grid - result.state.electrons,
        result.grid_points,
        result.state.history.len()
    );
    (d, d * l.powi(3), rest)
}

/// H2 has no dipole. With a pure functional there is no `L⁻³` term at all:
/// at 14 Bohr the periodic energy is the molecular one to a few
/// microhartree, where Hartree–Fock is off by 3.7 millihartree. A hybrid
/// carries its fraction of the Hartree–Fock coefficient.
#[test]
fn hydrogen_has_no_inverse_volume_term_without_exact_exchange() {
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let level = GridSettings::medium();
    let hartree_fock = isolated(&atoms, "STO-3G");
    let hf_coefficient = -(4.0 * PI / 3.0) * hartree_fock.spread;
    println!(
        "Hartree-Fock coefficient {hf_coefficient:.6} (spread {:.6})",
        hartree_fock.spread
    );
    let references = [
        reference(&atoms, Box::new(Svwn), level),
        reference(&atoms, Box::new(Pbe), level),
        reference(&atoms, Box::new(Pbe0), level),
        reference(&atoms, Box::new(B3lyp), level),
    ];
    let functionals: [&dyn Functional; 4] = [&Svwn, &Pbe, &Pbe0, &B3lyp];
    let near = periodic(&atoms, 10.0, level, &functionals);
    let far = periodic(&atoms, 14.0, level, &functionals);
    for ((reference, near), far) in references.iter().zip(&near).zip(&far) {
        let (d10, _, rest10) = row(reference, near, 10.0);
        let (d14, coefficient, rest14) = row(reference, far, 14.0);
        assert!(reference.dipole_squared < 1e-20);
        assert!(rest14.abs() < 6e-6, "{}: {rest14:e}", reference.name);
        assert!(
            rest10.abs() > 50.0 * rest14.abs(),
            "not falling faster than L⁻³"
        );
        if reference.fraction == 0.0 {
            // Nothing to remove: the raw difference is already this small,
            // under a five-hundredth of what Hartree-Fock leaves at the
            // same edge.
            assert!(d14.abs() < 6e-6, "{}: {d14:e}", reference.name);
            assert!(d14.abs() < 2e-3 * (hf_coefficient / 14.0_f64.powi(3)).abs());
            assert!(d10.abs() > 50.0 * d14.abs());
            assert_eq!(
                far.state.energy_exchange.to_bits(),
                0,
                "exactly zero: never built"
            );
        } else {
            // The fitted coefficient is the fraction of the Hartree-Fock one.
            let expected = reference.fraction * hf_coefficient;
            println!(
                "{:6} coefficient {coefficient:.6} against {} × {hf_coefficient:.6} = {expected:.6}",
                reference.name, reference.fraction
            );
            assert!(
                (coefficient / expected - 1.0).abs() < 5e-3,
                "{}: {coefficient} against {expected}",
                reference.name
            );
            assert!((far.exchange_fraction - reference.fraction).abs() < 1e-15);
        }
        assert!((far.state.electrons - 2.0).abs() < 1e-9);
        assert!((far.electrons_on_grid - 2.0).abs() < 2e-5);
    }
}

/// The grid dependence of the limit: both quadratures converge, the periodic
/// electron count with them, and what is left is the same on the two finer
/// grids — it is not a quadrature error (see the module documentation).
#[test]
fn the_hydrogen_limit_does_not_depend_on_the_grid_beyond_the_medium_level() {
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let mut rows = Vec::new();
    for (label, level) in [
        ("35/17", GridSettings::coarse()),
        ("60/29", GridSettings::medium()),
        ("60/41", coarse_grid(60, 41)),
    ] {
        let reference = reference(&atoms, Box::new(Pbe), level);
        let result = periodic(&atoms, 14.0, level, &[&Pbe]);
        println!("grid {label}:");
        let (d, _, _) = row(&reference, &result[0], 14.0);
        rows.push((d, result[0].electrons_on_grid - 2.0));
    }
    assert!(rows[0].0.abs() < 2e-4 && rows[1].0.abs() < 6e-6 && rows[2].0.abs() < 6e-6);
    assert!(
        (rows[1].0 - rows[2].0).abs() < 3e-7,
        "the two finer grids disagree"
    );
    assert!(rows[0].1.abs() < 5e-4 && rows[1].1.abs() < 1e-6 && rows[2].1.abs() < 1e-7);
}

/// The tight statement of the limit: PBE with a near-complete auxiliary set
/// against the molecular PBE energy with exact four-centre integrals. No
/// `L⁻³` term and no fit residual: within a microhartree from 14 Bohr, and a
/// tenth of that at 22, where Hartree–Fock in the same cell is still off by
/// a millihartree before its law is removed.
#[test]
fn hydrogen_reaches_the_exact_molecular_energy_with_a_complete_fit() {
    use qemicore_basis::BasisSet;
    use qemicore_scf::driver::FockBuild;
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let level = GridSettings::medium();
    let exact = molecular_ks_with(&atoms, "STO-3G", Box::new(Pbe), level, FockBuild::Dense);
    let fitted = molecular_ks(&atoms, "STO-3G", Box::new(Pbe), level);
    println!(
        "molecular PBE: four-centre {:.10}, fitted {:.10}, fit error {:+.2e}",
        exact.energy_total,
        fitted.energy_total,
        fitted.energy_total - exact.energy_total
    );
    let ctx = Ctx::new();
    let mut differences = Vec::new();
    for l in [14.0, 18.0, 22.0] {
        let shifted: Vec<(u32, [f64; 3])> = atoms
            .iter()
            .map(|&(z, r)| (z, [r[0] + 0.37 * l, r[1] + 0.41 * l, r[2] + 0.45 * l]))
            .collect();
        let crystal = crystal(cube(l), &shifted);
        let basis = BasisSet::build("STO-3G", &molecule(&shifted)).expect("basis");
        let auxiliary = even_tempered_auxiliary(&shifted);
        let cell = Cell::from_basis_sets(&ctx, &crystal, 0, basis, auxiliary).expect("cell");
        let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
        let settings = Settings {
            eta: 0.1,
            ..Settings::default()
        };
        let ks = KsSettings {
            grid: level,
            ..KsSettings::default()
        };
        let result = rks::run(&ctx, &cell, &kpoints, &Pbe, &settings, &ks).expect("PBE");
        let d = result.state.energy_total - exact.energy_total;
        let whole = result.state.auxiliary_retained[0] == result.state.auxiliary_functions;
        println!(
            "complete fit, L {l:4.1}: E − E_mol {d:+.3e} (× L⁵ {:+.3}), fit whole: {whole}",
            d * l.powi(5)
        );
        differences.push(d.abs());
    }
    assert!(differences[0] < 1.5e-6 && differences[1] < 1e-6 && differences[2] < 2e-7);
    assert!(differences[1] < differences[0] && differences[2] < differences[1]);
    let hartree_fock = (4.0 * PI / 3.0) * isolated(&atoms, "STO-3G").spread / 22.0_f64.powi(3);
    assert!(hartree_fock > 9e-4 && hartree_fock > 4000.0 * differences[2]);
}

/// Water: polar, with a cycle symmetry does not fix. PBE keeps the dipole
/// term alone; PBE0 adds a quarter of the spread term, with the spread of
/// its own orbitals.
#[test]
fn water_keeps_its_dipole_term_and_a_hybrid_its_fraction_of_the_spread() {
    let atoms = [
        (8, [0.0, 0.0, 0.0]),
        (1, [0.0, 1.43, 1.11]),
        (1, [0.0, -1.43, 1.11]),
    ];
    let level = GridSettings::medium();
    let references = [
        reference(&atoms, Box::new(Pbe), level),
        reference(&atoms, Box::new(Pbe0), level),
    ];
    let functionals: [&dyn Functional; 2] = [&Pbe, &Pbe0];
    let near = periodic(&atoms, 12.0, level, &functionals);
    let far = periodic(&atoms, 16.0, level, &functionals);
    for ((reference, near), far) in references.iter().zip(&near).zip(&far) {
        let (_, _, rest12) = row(reference, near, 12.0);
        let (d16, coefficient, rest16) = row(reference, far, 16.0);
        assert!(far.state.history.len() > 2);
        println!(
            "{:6} coefficient {coefficient:.5} against {:.5}",
            reference.name, reference.law
        );
        assert!(rest16.abs() < 4e-5, "{}: {rest16:e}", reference.name);
        assert!(rest16.abs() * 3.0 < rest12.abs(), "not falling as L⁻⁵");
        // The dipole term is being tested: without it the law fails.
        let without = d16 - (reference.law + 2.0 * PI / 3.0 * reference.dipole_squared) / 4096.0;
        assert!(without.abs() > 5.0 * rest16.abs());
    }
    // The hybrid's coefficient exceeds the pure one by a quarter of the
    // spread term, which the dipole term alone does not explain.
    let spread_term = references[1].law + 2.0 * PI / 3.0 * references[1].dipole_squared;
    let measured = (far[1].state.energy_total
        - references[1].energy
        - (far[0].state.energy_total - references[0].energy))
        * 16.0_f64.powi(3);
    println!("hybrid minus pure coefficient {measured:.5} against c (4π/3) Ω = {spread_term:.5}");
    assert!((measured / spread_term - 1.0).abs() < 3e-2);
}
