//! Independence of every numerical parameter.
//!
//! The range-separation exponent, the three lattice-sum thresholds and the
//! auxiliary basis are varied one at a time. The first four are truncations of
//! convergent sums: the energy must move by less than the estimate the run
//! reports. The auxiliary basis is a real approximation with no a-priori
//! estimate; its effect is held against the same change measured in the
//! molecular code.

mod common;

use common::*;
use qemicore_common::ctx::Ctx;
use qemicore_gbloch::{Cell, KPoints, Settings, rhf};

fn energy(settings: &Settings, divisions: [u32; 3]) -> (f64, f64) {
    let r = energy_per_cell(SKEW, &h2_he(), [1, 1, 1], divisions, "STO-3G", settings);
    (r.energy_total, r.energy_estimate)
}

/// The compensating exponent moves terms between the real-space and the
/// reciprocal sum and must cancel: a factor of eight in `η`, on a mesh with
/// complex Bloch phases.
#[test]
fn the_energy_does_not_depend_on_the_range_separation() {
    let base = Settings::default();
    let (reference, estimate) = energy(&base, [2, 1, 1]);
    let mut worst = 0.0_f64;
    for eta in [0.1, 0.4, 0.8] {
        let (e, _) = energy(&Settings { eta, ..base }, [2, 1, 1]);
        println!("eta {eta:4.1}: E {e:.10}  change {:+.2e}", e - reference);
        worst = worst.max((e - reference).abs());
    }
    println!("eta 0.2: E {reference:.10}  reported estimate {estimate:.2e}");
    assert!(
        worst < estimate,
        "{worst:e} against the estimate {estimate:e}"
    );
    assert!(worst < 2e-7, "{worst:e}");
}

/// Each lattice-sum threshold tightened by two to three decades.
#[test]
fn the_energy_does_not_depend_on_the_lattice_sum_thresholds() {
    let base = Settings::default();
    let (reference, estimate) = energy(&base, [1, 1, 1]);
    let cases = [
        (
            "pair_threshold 1e-9 → 1e-11",
            Settings {
                pair_threshold: 1e-11,
                ..base
            },
        ),
        (
            "short_range_threshold 1e-9 → 1e-11",
            Settings {
                short_range_threshold: 1e-11,
                ..base
            },
        ),
        (
            "reciprocal_threshold 1e-10 → 1e-13",
            Settings {
                reciprocal_threshold: 1e-13,
                ..base
            },
        ),
    ];
    println!("defaults: E {reference:.10}  reported estimate {estimate:.2e}");
    for (label, settings) in cases {
        let (e, _) = energy(&settings, [1, 1, 1]);
        println!("{label}: change {:+.2e}", e - reference);
        assert!(
            (e - reference).abs() < estimate,
            "{label}: {:e}",
            e - reference
        );
    }
    // And loosened: the estimate must grow with the error it estimates.
    let loose = Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        ..base
    };
    let (e, loose_estimate) = energy(&loose, [1, 1, 1]);
    println!(
        "both real-space thresholds at 1e-6: change {:+.2e}, estimate {loose_estimate:.2e}",
        e - reference
    );
    assert!((e - reference).abs() < loose_estimate);
    assert!(loose_estimate > 100.0 * estimate);
}

/// The auxiliary basis: the periodic energy changes between two fitting sets
/// by what the molecular density-fitted energy changes by, in the limit of a
/// large cell.
///
/// The approach to that limit is slow, and for a reason worth stating. The
/// periodic fit minimises the self-energy of the residual under the
/// zero-average kernel `ψ = 1/r − ξ + …`, which does not penalise a residual
/// *charge*; the molecular Coulomb metric does. The two fits therefore differ
/// by `ξ` times products of residual charges, and `ξ = 2.837/L`. A set fitted
/// for correlation (`RIFIT`) leaves larger residual charges than one fitted
/// for Coulomb and exchange (`JKFIT`), which is what is seen here.
#[test]
fn the_auxiliary_basis_changes_the_energy_as_it_does_in_the_molecule() {
    const RIFIT: &str = "cc-pVDZ-RIFIT";
    let atoms = [(1, [3.0, 3.1, 3.2]), (1, [3.0, 3.1, 4.6])];
    let ctx = Ctx::new();
    let molecular =
        molecular_rhf(&atoms, "6-31G", Some(RIFIT)) - molecular_rhf(&atoms, "6-31G", Some(JKFIT));
    assert!(
        molecular.abs() > 1e-6,
        "the two sets do not differ enough to test anything"
    );
    let gap = |l: f64| {
        let crystal = crystal(cube(l), &atoms);
        let periodic = |auxiliary: &str| {
            let cell = Cell::new(&ctx, &crystal, 0, "6-31G", auxiliary).expect("cell");
            let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
            let settings = Settings {
                eta: 0.1,
                ..Settings::default()
            };
            rhf::run(&ctx, &cell, &kpoints, &settings)
                .expect("RHF")
                .energy_total
        };
        let change = periodic(RIFIT) - periodic(JKFIT);
        println!(
            "L {l}: JKFIT → RIFIT changes the periodic energy by {change:+.3e}, the molecular by {molecular:+.3e}"
        );
        (change - molecular).abs()
    };
    let (near, far) = (gap(12.0), gap(20.0));
    assert!(far < 0.15 * molecular.abs(), "L = 20: {far:e}");
    assert!(
        far < 0.6 * near,
        "the difference is not closing with the cell: {near:e} → {far:e}"
    );
}
