//! A dispersion-bound complex: the helium dimer with ωB97M-V.
//!
//! Two closed-shell atoms attract only through correlation between distant
//! electrons, which no functional of the density at a point can describe.
//! What this test shows is that the assembled functional binds the dimer,
//! and that it is the nonlocal term that does it: with the VV10 energy taken
//! out, the rest of the functional is repulsive where the dimer sits.
//!
//! The helium dimer is used because it is affordable in a debug build
//! (eighteen functions in aug-cc-pVDZ). Its well is the shallowest there is,
//! 0.02 kcal/mol, so the quadratures are finer than the functional's floor.
//! The curve is **not** counterpoise corrected and aug-cc-pVDZ is far from
//! the basis-set limit the functional was trained at, so the well depth and
//! position printed are those of this basis; the neon and argon curves
//! measured the same way in an optimised build are in the method card of
//! `qemicore_dft::range_separated`.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::wb97m_v::Wb97mV;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::range_separated::{self, Integrals, Job, Reference};
use qemicore_ints::Screening;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::finite_basis::contributed;

const KCAL_PER_HARTREE: f64 = 627.509_474;

/// Total energy and nonlocal correlation energy of helium atoms on the `z`
/// axis at the given positions, in Ångström.
fn energies(ctx: &Ctx, positions: &[f64]) -> (f64, f64) {
    let mol = Molecule::new(
        positions
            .iter()
            .map(|&z| Atom::new("He", Point::angstrom(0.0, 0.0, z)).expect("He"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("aug-cc-pVDZ", &mol).expect("basis");
    let job = Job {
        mol: &mol,
        basis: &basis,
        grid: GridSettings {
            radial: 99,
            angular_degree: 29,
            prune: true,
        },
        nonlocal_grid: GridSettings {
            radial: 40,
            angular_degree: 17,
            prune: true,
        },
        integrals: Integrals::Dense,
        screening: Screening { threshold: 0.0 },
        reference: Reference::Restricted,
        scf: contributed::Settings::default().scf,
        guess: None,
    };
    let outcome = range_separated::run(ctx, Box::new(Wb97mV), &job).expect("scf");
    (outcome.energy_total, outcome.evaluation.nonlocal)
}

/// The helium dimer is bound by the nonlocal correlation and by nothing else
/// in the functional.
#[test]
fn the_helium_dimer_is_bound_by_the_nonlocal_term() {
    let ctx = Ctx::new();
    let (atom, atom_nonlocal) = energies(&ctx, &[0.0]);
    println!("He/aug-cc-pVDZ: E = {atom:.8} Eh, E_c^VV10 = {atom_nonlocal:.6} Eh");
    println!(" R / Å | ωB97M-V | VV10 part | without VV10   (kcal/mol, no counterpoise)");
    let mut curve = Vec::new();
    for separation in [2.4, 2.8, 3.0, 3.2, 3.6, 5.0] {
        let (dimer, dimer_nonlocal) = energies(&ctx, &[0.0, separation]);
        let total = (dimer - 2.0 * atom) * KCAL_PER_HARTREE;
        let nonlocal = (dimer_nonlocal - 2.0 * atom_nonlocal) * KCAL_PER_HARTREE;
        println!(
            " {separation:5.2} | {total:+8.4} | {nonlocal:+8.4} | {:+8.4}",
            total - nonlocal
        );
        curve.push((separation, total, nonlocal));
    }
    let (minimum_at, depth, nonlocal_at_minimum) =
        curve
            .iter()
            .copied()
            .fold((0.0, f64::INFINITY, 0.0), |best, point| {
                if point.1 < best.1 { point } else { best }
            });
    println!(
        "well: {:.4} kcal/mol near {minimum_at:.1} Å on this grid of distances; the accepted \
         helium dimer well is 0.022 kcal/mol at 2.97 Å (recalled, not read)",
        -depth
    );

    // A minimum inside the scanned range, of the right order of magnitude.
    assert!((2.8..=3.2).contains(&minimum_at), "minimum at {minimum_at}");
    assert!(depth < -0.01 && depth > -0.06, "depth {depth}");
    assert!(curve[0].1 > 0.0, "the wall at 2.4 Å is repulsive");
    // The nonlocal term supplies most of the binding at the minimum.
    assert!(
        nonlocal_at_minimum < 0.6 * depth,
        "{nonlocal_at_minimum} of {depth}"
    );
    // Inside the minimum the rest of the functional is repulsive where the
    // whole is bound.
    let (_, total, nonlocal) = curve[1];
    assert!(total < -0.01, "at 2.8 Å the dimer is bound: {total}");
    assert!(
        total - nonlocal > 0.0,
        "without VV10 it is not: {}",
        total - nonlocal
    );
    // The nonlocal contribution is attractive everywhere and decays.
    assert!(
        curve
            .windows(2)
            .all(|pair| pair[0].2 < pair[1].2 && pair[1].2 < 0.0)
    );
    // Far apart only the nonlocal term is left, to the noise of the
    // semilocal quadrature on this grid: 0.003 kcal/mol, five microhartree.
    // (On a (250, 53) grid the remainder at 5 Å is below 1e-4 kcal/mol; the
    // paper integrates its rare-gas curves on (500, 974) for this reason.)
    let (_, total, nonlocal) = curve[5];
    assert!(nonlocal < 0.0 && nonlocal > -0.005, "{nonlocal}");
    assert!((total - nonlocal).abs() < 6e-3, "{total} vs {nonlocal}");
}
