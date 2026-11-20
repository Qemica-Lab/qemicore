//! Supercell–k-point equivalence: an exact identity of Bloch's theorem.
//!
//! The energy per cell of a primitive cell sampled on an `n₁×n₂×n₃` Γ-centred
//! mesh is the Γ-point energy per primitive cell of the `n₁×n₂×n₃` supercell.
//! Nothing in the two calculations is shared except the kernels: the supercell
//! has a real problem with a larger basis, a larger fit and one Madelung
//! constant; the mesh has complex Bloch phases, a metric per momentum transfer,
//! k-point weights and the Madelung constant of the folded lattice. Agreement
//! therefore tests the phases, the exchange-divergence treatment and the
//! weights together.
//!
//! Every lattice-sum cut in this crate is a function of the geometry of the
//! term alone and symmetric in the two orbital shells, so the two calculations
//! keep exactly the same terms and agree to rounding whatever the thresholds
//! are, provided
//! the metric keeps every auxiliary function in both (asserted in each case:
//! where functions are discarded the two fits differ, and so do the
//! energies). The loose cases below use that to stay fast, and one case runs
//! at the defaults.

mod common;

use common::*;
use qemicore_gbloch::Settings;

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        ..Settings::default()
    }
}

/// Whether the fit kept every auxiliary function at every momentum transfer.
fn whole(result: &qemicore_gbloch::rhf::RhfResult) -> bool {
    result
        .auxiliary_retained
        .iter()
        .all(|&rank| rank == result.auxiliary_functions)
}

fn compare(label: &str, n: [u32; 3], settings: &Settings, tolerance: f64) {
    let atoms = h2_he();
    let folded = energy_per_cell(SKEW, &atoms, [1, 1, 1], n, "STO-3G", settings);
    let unfolded = energy_per_cell(SKEW, &atoms, n, [1, 1, 1], "STO-3G", settings);
    let difference = folded.energy_total - unfolded.energy_total;
    println!(
        "{label}: mesh {:.10} supercell {:.10} difference {difference:.2e} ({} cycles)",
        folded.energy_total,
        unfolded.energy_total,
        folded.history.len()
    );
    assert!(
        folded.history.len() > 2,
        "the cycle is fixed by symmetry and tests nothing"
    );
    assert!(
        whole(&folded) && whole(&unfolded),
        "the fit discarded functions"
    );
    assert!(difference.abs() < tolerance, "{label}: {difference:e}");
}

/// A triclinic H2 + He crystal at the default (tight) settings, two cells
/// along the first lattice vector.
#[test]
fn a_two_point_mesh_equals_the_doubled_cell_at_default_settings() {
    compare(
        "2x1x1 default",
        [2, 1, 1],
        &Settings {
            convergence: 1e-8,
            ..Settings::default()
        },
        1e-11,
    );
}

/// Three cells: the mesh has a k-point that is not its own time reverse, so
/// the Fock matrices are genuinely complex.
#[test]
fn a_three_point_mesh_equals_the_tripled_cell() {
    compare("1x3x1 loose", [1, 3, 1], &loose(), 1e-11);
}

/// All three directions at once.
#[test]
fn a_2x2x2_mesh_equals_the_2x2x2_supercell() {
    compare("2x2x2 loose", [2, 2, 2], &loose(), 1e-11);
}

/// Rock-salt LiH in a compact minimal basis: p functions, two species and an
/// fcc lattice.
#[test]
fn rock_salt_lithium_hydride_folds_exactly() {
    let settings = Settings {
        pair_threshold: 1e-5,
        short_range_threshold: 1e-5,
        reciprocal_threshold: 1e-7,
        ..loose()
    };
    let start = std::time::Instant::now();
    let folded = lih_energy_per_cell(7.716, [1, 1, 1], [2, 1, 1], &settings);
    let unfolded = lih_energy_per_cell(7.716, [2, 1, 1], [1, 1, 1], &settings);
    let difference = folded.energy_total - unfolded.energy_total;
    println!(
        "LiH 2x1x1: mesh {:.10} supercell {:.10} difference {difference:.2e} gap {:.4} in {:?}",
        folded.energy_total,
        unfolded.energy_total,
        folded.gap,
        start.elapsed()
    );
    assert!(
        whole(&folded) && whole(&unfolded),
        "the fit discarded functions"
    );
    assert!(folded.history.len() > 2);
    assert!(difference.abs() < 1e-11, "{difference:e}");
}
