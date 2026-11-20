//! The molecular limit: one molecule in a large cubic cell at Γ.
//!
//! As the cell grows the energy must approach the molecular RHF energy, which
//! here comes from the molecular SCF with the same density-fitted Fock build
//! and the same auxiliary set, so the only difference is the periodic images.
//! The leading difference is known in closed form. The potential of a unit
//! charge with its images and background in a cube of edge `L`, with zero
//! average, is `ψ(r) = 1/r − ξ + (2π/3L³) r² + O(r⁴/L⁵)`.
//!
//! - Electrostatics: `½ Σ q_i q_j ψ(r_ij)` over a neutral charge distribution
//!   picks up `(π/3L³) Σ q_i q_j r_ij² = −(2π/3L³)|μ|²`, the interaction of the
//!   dipole `μ` with its images under conducting boundary conditions.
//! - Exchange: with the Madelung term the kernel is `1/r + (2π/3L³) r²`, and
//!   `−Σ_ij ∫∫ ρ_ij ρ_ji r₁₂²` over occupied orbitals is `−2Ω_I`, with
//!   `Ω_I = Σ_i ⟨i|r²|i⟩ − Σ_ij |⟨i|r|j⟩|²` their gauge-invariant spread.
//!
//! So `E(L) = E_mol − [(4π/3) Ω_I + (2π/3)|μ|²] / L³ + O(L⁻⁵)`. Both moments
//! come from the molecular code — its orbitals and the molecular engine's
//! moment integrals — so the test holds the periodic energy to an independent
//! closed form, not to a fit of its own trend. A non-polar molecule still
//! converges as `L⁻³`, through the exchange term.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::{Cell, KPoints, Settings, rhf};

/// `(E(L) − E_mol)` for the molecule placed off-centre in a cube of edge `l`.
fn excess(atoms: &[(u32, [f64; 3])], basis: &str, l: f64, reference: f64) -> f64 {
    let ctx = Ctx::new();
    let shifted: Vec<(u32, [f64; 3])> = atoms
        .iter()
        .map(|&(z, r)| (z, [r[0] + 0.37 * l, r[1] + 0.41 * l, r[2] + 0.45 * l]))
        .collect();
    let crystal = crystal(cube(l), &shifted);
    let cell = Cell::new(&ctx, &crystal, 0, basis, JKFIT).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    // A soft separation keeps the reciprocal sum of a large cell short; the
    // energy does not depend on it (see the parameter suite).
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    let result = rhf::run(&ctx, &cell, &kpoints, &settings).expect("RHF");
    assert!((result.electrons - cell.electrons() as f64).abs() < 1e-9);
    result.energy_total - reference
}

struct Row {
    coefficient: f64,
    corrected: f64,
}

fn table(name: &str, atoms: &[(u32, [f64; 3])], edges: &[f64]) -> (f64, f64, Vec<Row>) {
    let iso = isolated(atoms, "STO-3G");
    let exact = molecular_rhf(atoms, "STO-3G", None);
    let law = -(4.0 * PI / 3.0) * iso.spread - (2.0 * PI / 3.0) * iso.dipole_squared;
    println!(
        "{name}: molecular RHF {:.10} (fitted), {exact:.10} (four-centre), fit error {:.2e}",
        iso.energy,
        iso.energy - exact
    );
    println!(
        "{name}: spread {:.6} Bohr², |μ|² {:.6}, predicted coefficient {law:.6}",
        iso.spread, iso.dipole_squared
    );
    let rows = edges
        .iter()
        .map(|&l| {
            let d = excess(atoms, "STO-3G", l, iso.energy);
            let row = Row {
                coefficient: d * l.powi(3),
                corrected: d - law / l.powi(3),
            };
            println!(
                "{name}: L {l:5.1}  E − E_mol {d:+.3e}  × L³ {:+.6}  after the L⁻³ law {:+.3e}",
                row.coefficient, row.corrected
            );
            row
        })
        .collect();
    (law, -(4.0 * PI / 3.0) * iso.spread, rows)
}

/// H2: non-polar, so the whole `L⁻³` term is the exchange one.
#[test]
fn hydrogen_approaches_the_molecular_energy_by_the_derived_law() {
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let (law, _, rows) = table("H2", &atoms, &[10.0, 14.0, 18.0]);
    assert!(
        (rows[2].coefficient / law - 1.0).abs() < 2e-3,
        "coefficient at L = 18"
    );
    assert!(
        rows[1].corrected.abs() < 1e-5,
        "L = 14: {:e}",
        rows[1].corrected
    );
    assert!(
        rows[2].corrected.abs() < 1e-6,
        "L = 18: {:e}",
        rows[2].corrected
    );
    assert!(rows[0].corrected.abs() > rows[1].corrected.abs());
}

/// Water: polar, p functions, an auxiliary basis reaching g, and a cycle that
/// symmetry does not fix. The dipole term is a tenth of the coefficient and
/// the law does not hold without it.
#[test]
fn water_approaches_the_molecular_energy_with_its_dipole_term() {
    let atoms = [
        (8, [0.0, 0.0, 0.0]),
        (1, [0.0, 1.43, 1.11]),
        (1, [0.0, -1.43, 1.11]),
    ];
    let (law, exchange_only, rows) = table("H2O", &atoms, &[12.0, 16.0]);
    let with_dipole = (rows[1].coefficient - law).abs();
    let without = (rows[1].coefficient - exchange_only).abs();
    assert!(
        with_dipole < 1e-2 * law.abs(),
        "coefficient at L = 16 is off by {with_dipole}"
    );
    assert!(
        without > 5.0 * with_dipole,
        "the dipole term is not being tested"
    );
    assert!(
        rows[1].corrected.abs() < 4e-5,
        "L = 16: {:e}",
        rows[1].corrected
    );
    assert!(
        rows[1].corrected.abs() * 3.0 < rows[0].corrected.abs(),
        "not falling as L⁻⁵"
    );
}
