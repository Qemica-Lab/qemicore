//! The self-consistent cycle against references that do not come from it: the
//! pseudopotential generator's own atomic energy, the variational principle,
//! translation and cell-choice invariance, the two energy expressions, and the
//! thread-count determinism contract.
//!
//! Cutoffs are well below the pseudopotentials' hints so the suite stays fast
//! in debug; each test says what that costs it.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use qemicore_common::{
    QError,
    ctx::{Ctx, Progress, ProgressSink},
    units::Energy,
};
use qemicore_dft::functional::{
    lda::Svwn,
    pbe::{Pbe, Pbe0},
    scan::Scan,
};
use qemicore_pbc::{kpoints::Centering, pseudo::library};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings, Spin},
    species::Species,
};

fn loose(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings
}

/// An isolated hydrogen pseudo-atom, approximated by a 9 Bohr box at 8 Ha.
///
/// The reference is the total energy and eigenvalue of the pseudo-atom that
/// the generator (ONCVPSP) wrote into the pseudopotential file: −0.458735 Ha
/// and −0.238602 Ha for the spin-unpolarised PBE atom. It tests every energy
/// term and convention at once — kinetic, local with its G = 0 term, nonlocal,
/// Hartree, exchange–correlation and Ewald. Box and cutoff this small leave a
/// few mHa; in release mode a 14 Bohr box at 36 Ha was measured at
/// −0.458889 Ha, 0.15 mHa from the reference.
#[test]
fn a_hydrogen_atom_in_a_box_reproduces_the_generators_atom() {
    let ctx = Ctx::new();
    let reference = Species::bundled(&ctx, 1).unwrap();
    let atom = common::crystal(&ctx, common::cubic(9.0), &[(1, [0.5; 3])]);
    let mut settings = loose(8.0, [1, 1, 1]);
    settings.extra_bands = 1;
    settings.occupations = Occupations::FermiDirac { width: 0.002 };
    let ground = scf::run(&ctx, &atom, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let energy = ground.energies.total;
    let level = ground.kpoints[0].eigenvalues[0][0];
    let reference_energy = reference.atom_energy.unwrap();
    let reference_level = reference.orbitals()[0].energy;
    println!(
        "H atom: E = {energy:.6} Ha (generator {reference_energy:.6}), ε_1s = {level:.6} Ha (generator {reference_level:.6})"
    );
    assert!((reference_energy + 0.458_734_65).abs() < 1e-8);
    assert!((energy - reference_energy).abs() < 6e-3, "{energy}");
    assert!((level - reference_level).abs() < 6e-3, "{level}");
    // The half-filled level carries the Fermi–Dirac entropy of one state: −σ·2 ln 2.
    assert!((ground.energies.entropy + 0.002 * 2.0 * 2.0_f64.ln()).abs() < 1e-9);
    assert!((ground.energies.total - ground.energies.harris_foulkes).abs() < 1e-7);
    assert!(ground.warnings.iter().any(|w| w.contains("low hint")));
}

/// A hydrogen atom polarises completely: moment one, energy below the
/// unpolarised atom, majority level below the minority one — whether the
/// moment is imposed with fixed occupations or found under smearing with a
/// shared Fermi level. A 7 Bohr box at 4 Ha keeps this fast; the energies are
/// those of that crude box and only their order is asserted.
#[test]
fn a_hydrogen_atom_polarises_with_a_fixed_and_with_a_free_moment() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.5; 3])]);
    let mut settings = loose(4.0, [1, 1, 1]);
    settings.extra_bands = 1;
    settings.occupations = Occupations::FermiDirac { width: 0.002 };
    let unpolarised = scf::run(&ctx, &atom, &Pbe, &settings).unwrap();
    let mut fixed = settings;
    fixed.occupations = Occupations::Fixed;
    fixed.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    let magnetic = scf::run(&ctx, &atom, &Pbe, &fixed).unwrap();
    assert!(unpolarised.converged && magnetic.converged);
    let (moment, absolute) = magnetic.magnetisation.unwrap();
    println!(
        "H atom in a 7 Bohr box: unpolarised {:.6} Ha, polarised {:.6} Ha, moment {moment}",
        unpolarised.energies.total, magnetic.energies.total
    );
    assert!((moment - 1.0).abs() < 1e-9 && (absolute - 1.0).abs() < 1e-9);
    // Spin polarisation lowers the PBE hydrogen atom by about 0.04 Ha.
    assert!(magnetic.energies.total < unpolarised.energies.total - 0.02);
    assert!(magnetic.kpoints[0].eigenvalues[0][0] < magnetic.kpoints[0].eigenvalues[1][0]);
    assert!(
        magnetic.density[1].iter().all(|&x| x == 0.0),
        "the empty channel stays empty"
    );
    let mut free = settings;
    free.occupations = Occupations::Gaussian { width: 0.002 };
    free.spin = Spin::Collinear {
        initial_moment: 0.6,
        fixed_moment: None,
    };
    let relaxed = scf::run(&ctx, &atom, &Pbe, &free).unwrap();
    assert!(relaxed.converged);
    assert!((relaxed.magnetisation.unwrap().0 - 1.0).abs() < 1e-6);
    assert!((relaxed.energies.total - magnetic.energies.total).abs() < 1e-6);
}

/// More plane waves can only lower the Kohn–Sham energy; the direct and
/// Harris–Foulkes expressions agree at self-consistency; the terms add up; the
/// density integrates to the electron count.
#[test]
fn silicon_energy_falls_with_cutoff_and_the_two_energy_expressions_agree() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut previous = f64::INFINITY;
    for cutoff in [3.0, 4.0, 5.0] {
        let mut settings = loose(cutoff, [2, 2, 2]);
        settings.kmesh.centering = Centering::MonkhorstPack;
        let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
        assert!(ground.converged);
        let e = ground.energies;
        println!(
            "Si at {cutoff} Ha: E = {:.8} Ha in {} cycles",
            e.total,
            ground.history.len()
        );
        assert!(e.total < previous, "{} is not below {previous}", e.total);
        previous = e.total;
        assert!((e.total - e.harris_foulkes).abs() < 1e-8);
        let sum = e.kinetic + e.local + e.nonlocal + e.hartree + e.xc + e.ewald;
        assert!((sum - e.total).abs() < 1e-12);
        assert!(e.entropy == 0.0 && e.free == e.total && e.zero_width == e.total);
        assert!(e.kinetic > 0.0 && e.hartree > 0.0 && e.xc < 0.0 && e.ewald < 0.0);
        let grid = ground.system().grid();
        let electrons: f64 = ground.density[0].iter().sum::<f64>()
            * ground.system().cell().volume()
            / grid.len() as f64;
        assert!((electrons - 8.0).abs() < 1e-10 && ground.electrons == 8.0);
        let weights: f64 = ground.kpoints.iter().map(|k| k.weight).sum();
        assert!((weights - 1.0).abs() < 1e-14);
        for k in &ground.kpoints {
            assert_eq!(k.occupations[0], vec![1.0, 1.0, 1.0, 1.0]);
            assert!(k.eigenvalues[0].windows(2).all(|w| w[0] <= w[1]));
        }
        // The first cycle is far from converged and the history says so.
        assert!(ground.history[0].density_residual > 1e-2);
        assert!(ground.history.last().unwrap().density_residual < 1e-6);
    }
}

/// Caller-supplied pseudopotentials enter the regular-mesh cycle through
/// `scf::run_with_species`: given the bundled potential it is `scf::run` to the
/// bit, on the space-group-reduced mesh and from a warm start; a second
/// potential for the same element and a site without one are refused.
#[test]
fn supplied_species_reproduce_the_bundled_cycle_and_must_cover_every_site() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = loose(3.0, [2, 2, 2]);
    settings.symmetry = scf::Symmetry::SpaceGroup;
    let bundled = Species::bundled(&ctx, 14).unwrap();
    let plain = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    let supplied = scf::run_with_species(
        &ctx,
        &silicon,
        std::slice::from_ref(&bundled),
        &Pbe,
        &settings,
        None,
    )
    .unwrap();
    assert!(plain.converged && supplied.converged);
    assert_eq!(plain.energies.free, supplied.energies.free);
    assert_eq!(plain.kpoints.len(), supplied.kpoints.len());
    let warm = scf::run_from(&ctx, &silicon, &Pbe, &settings, &plain).unwrap();
    let warm_supplied = scf::run_with_species(
        &ctx,
        &silicon,
        std::slice::from_ref(&bundled),
        &Pbe,
        &settings,
        Some(&plain),
    )
    .unwrap();
    assert_eq!(warm.energies.free, warm_supplied.energies.free);
    let twice = [bundled.clone(), bundled];
    let duplicate = scf::run_with_species(&ctx, &silicon, &twice, &Pbe, &settings, None);
    assert!(matches!(duplicate, Err(QError::InvalidInput { .. })));
    let aluminium = Species::bundled(&ctx, 13).unwrap();
    let missing = scf::run_with_species(&ctx, &silicon, &[aluminium], &Pbe, &settings, None);
    assert!(matches!(missing, Err(QError::InvalidInput { .. })));
}

/// The semicore aluminium of the bundled semicore set runs through
/// `scf::run_with_species` with its eleven valence electrons: the 2s2p shell
/// sits far below the 3s3p bands, fully occupied, and the free energy is far
/// lower than the standard potential's (the core energy is now counted).
/// Far below its cutoff hints, so only the bookkeeping is tested.
#[test]
fn semicore_aluminium_carries_the_n2_shell_as_occupied_bands() {
    let ctx = Ctx::new();
    let aluminium = common::crystal(&ctx, common::fcc(7.6), &[(13, [0.0; 3])]);
    let mut settings = loose(8.0, [2, 2, 2]);
    settings.symmetry = scf::Symmetry::SpaceGroup;
    settings.extra_bands = 4;
    settings.occupations = Occupations::Cold { width: 0.02 };
    let semicore = Species::bundled_semicore(&ctx, 13).unwrap();
    assert_eq!(semicore.z_valence, 11.0);
    let ground =
        scf::run_with_species(&ctx, &aluminium, &[semicore], &Pbe, &settings, None).unwrap();
    assert!(ground.converged);
    assert_eq!(ground.electrons, 11.0);
    let standard = scf::run(&ctx, &aluminium, &Pbe, &settings).unwrap();
    assert!(ground.energies.free < standard.energies.free - 50.0);
    for k in &ground.kpoints {
        // 2s and the three 2p bands, filled, more than 27 eV below the valence.
        assert!(
            k.occupations[0][..4]
                .iter()
                .all(|&f| (f - 1.0).abs() < 1e-12)
        );
        assert!(k.eigenvalues[0][3] < k.eigenvalues[0][4] - 1.0);
    }
    assert!(matches!(
        Species::bundled_semicore(&ctx, 12),
        Err(QError::Unsupported { .. })
    ));
}

/// The refitted-model-core aluminium runs through `scf::run_with_species`
/// with the standard potential's three electrons and basis: same k points
/// and band count, a different energy (its model core and local potential
/// differ), and only aluminium is in the set.
#[test]
fn refitted_aluminium_keeps_the_standard_valence_and_basis() {
    let ctx = Ctx::new();
    let aluminium = common::crystal(&ctx, common::fcc(7.6), &[(13, [0.0; 3])]);
    let mut settings = loose(6.0, [2, 2, 2]);
    settings.symmetry = scf::Symmetry::SpaceGroup;
    settings.extra_bands = 4;
    settings.occupations = Occupations::Cold { width: 0.02 };
    let refit = Species::bundled_refit(&ctx, 13).unwrap();
    assert_eq!(refit.z_valence, 3.0);
    let ground = scf::run_with_species(&ctx, &aluminium, &[refit], &Pbe, &settings, None).unwrap();
    let standard = scf::run(&ctx, &aluminium, &Pbe, &settings).unwrap();
    assert!(ground.converged && standard.converged);
    assert_eq!(ground.electrons, 3.0);
    assert_eq!(ground.kpoints.len(), standard.kpoints.len());
    assert_eq!(
        ground.kpoints[0].eigenvalues[0].len(),
        standard.kpoints[0].eigenvalues[0].len()
    );
    assert!((ground.energies.free - standard.energies.free).abs() > 1e-4);
    assert!(matches!(
        Species::bundled_refit(&ctx, 14),
        Err(QError::Unsupported { .. })
    ));
}

/// A rigid shift of all atoms changes nothing physical. Kinetic, local,
/// nonlocal, Hartree and Ewald terms are exactly invariant; only the
/// exchange–correlation energy, evaluated on a real-space grid, is not. The
/// same lattice described by different primitive vectors uses the same plane
/// waves but a different grid.
#[test]
fn the_energy_is_invariant_under_translation_and_cell_choice_to_grid_aliasing() {
    let ctx = Ctx::new();
    let settings = loose(3.0, [2, 2, 2]);
    let lattice = common::fcc(10.26);
    let at = |shift: [f64; 3]| {
        common::crystal(
            &ctx,
            lattice,
            &[(14, shift), (14, std::array::from_fn(|a| 0.25 + shift[a]))],
        )
    };
    let reference = scf::run(&ctx, &at([0.0; 3]), &Pbe, &settings).unwrap();
    let shifted = scf::run(&ctx, &at([0.137, 0.052, -0.211]), &Pbe, &settings).unwrap();
    let (a, b) = (reference.energies, shifted.energies);
    println!(
        "translation: ΔE = {:e} Ha (xc {:e})",
        b.total - a.total,
        b.xc - a.xc
    );
    assert!((b.ewald - a.ewald).abs() < 1e-10);
    assert!((b.total - a.total).abs() < 2e-5);
    // a3 → a3 + a1: fractional coordinates transform as f1 → f1 − f3.
    let v = lattice.vectors_bohr();
    let other = common::lattice([v[0], v[1], std::array::from_fn(|x| v[2][x] + v[0][x])]);
    let recast = common::crystal(&ctx, other, &[(14, [0.0; 3]), (14, [0.0, 0.25, 0.25])]);
    let same = scf::run(&ctx, &recast, &Pbe, &settings).unwrap();
    println!("cell choice: ΔE = {:e} Ha", same.energies.total - a.total);
    assert_eq!(same.kpoints.len(), reference.kpoints.len());
    assert!((same.energies.ewald - a.ewald).abs() < 1e-9);
    assert!((same.energies.total - a.total).abs() < 2e-5);
}

/// A spin-polarised run constrained to zero moment is the unpolarised run in
/// different variables: two spin densities, the spin-resolved functional with
/// its cross-gradient term, half the model core in each channel. Energies,
/// forces and stress must coincide. A charged cell changes the electron count
/// and nothing else about the bookkeeping.
#[test]
fn zero_moment_polarised_silicon_equals_unpolarised_and_charge_changes_the_count() {
    let ctx = Ctx::new();
    let silicon = common::crystal(
        &ctx,
        common::fcc(10.26),
        &[(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])],
    );
    // 2.2 Ha: the identities below hold at any basis, and the 12³ grid of
    // this cutoff costs half of the 15³ grid of 3 Ha.
    let mut settings = loose(2.2, [2, 2, 2]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-9;
    let plain = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    let mut polarised = settings;
    polarised.spin = Spin::Collinear {
        initial_moment: 0.0,
        fixed_moment: Some(0.0),
    };
    let paired = scf::run(&ctx, &silicon, &Pbe, &polarised).unwrap();
    assert!(plain.converged && paired.converged);
    assert_eq!(paired.density.len(), 2);
    assert!((plain.energies.total - paired.energies.total).abs() < 1e-9);
    assert!((plain.energies.xc - paired.energies.xc).abs() < 1e-8);
    let (moment, absolute) = paired.magnetisation.unwrap();
    assert!(moment.abs() < 1e-10 && absolute < 1e-6);
    let (f, g) = (
        qemicore_pw::forces::run(&ctx, &plain).unwrap(),
        qemicore_pw::forces::run(&ctx, &paired).unwrap(),
    );
    let (s, t) = (
        qemicore_pw::stress::run(&ctx, &Pbe, &plain).unwrap(),
        qemicore_pw::stress::run(&ctx, &Pbe, &paired).unwrap(),
    );
    for atom in 0..2 {
        for axis in 0..3 {
            assert!((f.total[atom][axis] - g.total[atom][axis]).abs() < 1e-7);
            assert!((f.core[atom][axis] - g.core[atom][axis]).abs() < 1e-7);
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            assert!((s.total[a][b] - t.total[a][b]).abs() < 1e-8);
            assert!((s.xc[a][b] - t.xc[a][b]).abs() < 1e-8);
        }
    }
    // Two electrons removed: three filled bands, six electrons in the density.
    let mut charged = settings;
    charged.charge = 2.0;
    let ion = scf::run(&ctx, &silicon, &Pbe, &charged).unwrap();
    assert!(ion.converged && ion.electrons == 6.0);
    assert_eq!(ion.kpoints[0].occupations[0], vec![1.0, 1.0, 1.0]);
    let grid = ion.system().grid();
    let electrons: f64 =
        ion.density[0].iter().sum::<f64>() * ion.system().cell().volume() / grid.len() as f64;
    assert!((electrons - 6.0).abs() < 1e-10);
    assert!((ion.energies.alpha_z - plain.energies.alpha_z * 0.75).abs() < 1e-12);
    assert!((ion.energies.ewald - plain.energies.ewald).abs() < 1e-14);
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

#[test]
fn the_ground_state_is_bitwise_identical_on_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let silicon = common::crystal(
        &ctx,
        common::fcc(10.26),
        &[(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])],
    );
    // 2.2 Ha (a 12³ grid): bitwise identity does not depend on the basis, and
    // the single-thread run sets the wall time of this file.
    let mut settings = loose(2.2, [2, 2, 2]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings.occupations = Occupations::Gaussian { width: 0.01 };
    settings.extra_bands = 2;
    let run = |threads| {
        in_pool(threads, || {
            let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
            let forces = qemicore_pw::forces::run(&ctx, &ground).unwrap();
            let stress = qemicore_pw::stress::run(&ctx, &Pbe, &ground).unwrap();
            (ground, forces, stress)
        })
    };
    let (one, forces_one, stress_one) = run(1);
    assert!(one.converged);
    for threads in [2, 8] {
        let (other, forces, stress) = run(threads);
        assert_eq!(one.energies.total.to_bits(), other.energies.total.to_bits());
        assert_eq!(one.energies.free.to_bits(), other.energies.free.to_bits());
        assert_eq!(one.history.len(), other.history.len());
        assert!(
            one.density[0]
                .iter()
                .zip(&other.density[0])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(one.kpoints, other.kpoints);
        assert_eq!(forces_one, forces);
        assert_eq!(stress_one, stress);
    }
}

/// Aluminium has three electrons per cell and so cannot be an insulator: the
/// smeared occupations are fractional at the Fermi level and the free energy,
/// the internal energy and the σ → 0 estimate are ordered as the entropy term
/// dictates.
#[test]
fn aluminium_is_a_metal_with_a_consistent_free_energy() {
    let ctx = Ctx::new();
    let aluminium = common::crystal(&ctx, common::fcc(7.6), &[(13, [0.0; 3])]);
    for occupations in [
        Occupations::Gaussian { width: 0.02 },
        Occupations::FermiDirac { width: 0.01 },
        Occupations::MethfesselPaxton { width: 0.02 },
    ] {
        let mut settings = loose(4.0, [2, 2, 2]);
        settings.kmesh.centering = Centering::MonkhorstPack;
        settings.extra_bands = 5;
        settings.occupations = occupations;
        let ground = scf::run(&ctx, &aluminium, &Svwn, &settings).unwrap();
        assert!(ground.converged, "{occupations:?}");
        let e = ground.energies;
        println!(
            "Al {occupations:?}: E = {:.6}, F = {:.6}, σ→0 = {:.6}, E_F = {:.4}",
            e.total, e.free, e.zero_width, ground.fermi_levels[0]
        );
        assert!((e.free - (e.total + e.entropy)).abs() < 1e-14);
        assert!((e.total - e.harris_foulkes).abs() < 1e-7);
        let partial = ground
            .kpoints
            .iter()
            .flat_map(|k| k.occupations[0].iter())
            .filter(|f| **f > 0.02 && **f < 0.98)
            .count();
        assert!(partial > 0, "a metal has partially filled states");
        let filled: f64 = ground
            .kpoints
            .iter()
            .map(|k| 2.0 * k.weight * k.occupations[0].iter().sum::<f64>())
            .sum();
        assert!((filled - 3.0).abs() < 1e-9);
        if matches!(occupations, Occupations::MethfesselPaxton { .. }) {
            // First order: the leading error of F is quartic, so (E + 3F)/4.
            assert!((e.zero_width - 0.25 * (e.total + 3.0 * e.free)).abs() < 1e-14);
        } else {
            assert!(e.entropy < 0.0 && e.free < e.zero_width && e.zero_width < e.total);
        }
        // An LDA run on PBE pseudopotentials is flagged, not refused.
        assert!(
            ground
                .warnings
                .iter()
                .any(|w| w.contains("generated with PBE"))
        );
    }
    // Fixed occupations cannot hold three electrons in doubly occupied bands.
    assert!(matches!(
        scf::run(&ctx, &aluminium, &Svwn, &loose(4.0, [1, 1, 1])),
        Err(QError::InvalidInput { .. })
    ));
}

/// A run started from an earlier ground state converges to the same state in
/// fewer cycles and fewer Hamiltonian applications: from the same geometry,
/// from a neighbouring one, across a change of cutoff (the density is carried
/// between grids) and under a strain at a fixed reference lattice (density
/// and wavefunctions). The comparison is with independent cold runs, to the
/// self-consistency tolerance. The gain is real but modest away from the
/// trivial case — the cycle count falls with the logarithm of the starting
/// residual — and a change of k mesh alone was measured to gain nothing at
/// these sizes (9 cycles either way from 2×2×2 to 3×3×3), so it is not
/// asserted.
#[test]
fn a_warm_start_reaches_the_cold_result_in_fewer_cycles() {
    let ctx = Ctx::new();
    let at = |shift: f64, a: f64| {
        common::crystal(
            &ctx,
            common::fcc(a),
            &[
                (14, [0.01 + shift, -0.02, 0.015]),
                (14, [0.26, 0.235, 0.255]),
            ],
        )
    };
    let mut settings = loose(2.2, [2, 2, 1]);
    settings.kmesh.centering = Centering::MonkhorstPack;
    let silicon = at(0.0, 10.26);
    let cold = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    assert!(cold.converged);
    let check = |name: &str, warm: &scf::Ground, reference: &scf::Ground| {
        let applications =
            |g: &scf::Ground| -> u64 { g.history.iter().map(|i| i.applications).sum() };
        println!(
            "{name}: {} cycles and {} Hamiltonian applications warm, {} and {} cold; ΔE = {:e}",
            warm.history.len(),
            applications(warm),
            reference.history.len(),
            applications(reference),
            warm.energies.total - reference.energies.total
        );
        assert!(warm.converged && reference.converged);
        assert!(warm.history.len() < reference.history.len(), "{name}");
        assert!(applications(warm) < applications(reference), "{name}");
        assert!(
            (warm.energies.total - reference.energies.total).abs() < 1e-7,
            "{name}"
        );
        let grid = warm.system().grid();
        let electrons: f64 =
            warm.density[0].iter().sum::<f64>() * warm.system().cell().volume() / grid.len() as f64;
        assert!((electrons - 8.0).abs() < 1e-9);
    };
    // The same problem again: nothing is left to do but confirm it.
    let again = scf::run_from(&ctx, &silicon, &Pbe, &settings, &cold).unwrap();
    check("same geometry", &again, &cold);
    assert!(again.history.len() <= 3 && again.history[0].density_residual < 1e-4);
    // A displaced atom.
    let moved = at(0.004, 10.26);
    let reference = scf::run(&ctx, &moved, &Pbe, &settings).unwrap();
    check(
        "displaced atom",
        &scf::run_from(&ctx, &moved, &Pbe, &settings, &cold).unwrap(),
        &reference,
    );
    // A higher cutoff: another grid (12³ → 15³) and more plane waves.
    let mut finer = settings;
    finer.cutoff = Energy::hartree(3.0);
    let reference = scf::run(&ctx, &silicon, &Pbe, &finer).unwrap();
    let warm = scf::run_from(&ctx, &silicon, &Pbe, &finer, &cold).unwrap();
    assert_ne!(warm.system().grid().dims(), cold.system().grid().dims());
    check("higher cutoff", &warm, &reference);
    // A strained cell at a fixed reference lattice, as a cell relaxation
    // steps: the same integer plane waves, so the bands carry over too.
    let mut pinned = settings;
    pinned.reference_lattice = Some(common::fcc(10.26));
    let start = scf::run(&ctx, &silicon, &Pbe, &pinned).unwrap();
    let strained = at(0.0, 10.30);
    let reference = scf::run(&ctx, &strained, &Pbe, &pinned).unwrap();
    check(
        "strained cell",
        &scf::run_from(&ctx, &strained, &Pbe, &pinned, &start).unwrap(),
        &reference,
    );
    // A start with another number of spin channels is refused, not adapted.
    let mut polarised = settings;
    polarised.spin = Spin::Collinear {
        initial_moment: 0.0,
        fixed_moment: Some(0.0),
    };
    assert!(matches!(
        scf::run_from(&ctx, &silicon, &Pbe, &polarised, &cold),
        Err(QError::InvalidInput { field, .. }) if field == "pw.start"
    ));
}

struct CancelAfter {
    events: AtomicU64,
    limit: u64,
    ctx: std::sync::OnceLock<Ctx>,
}

impl ProgressSink for CancelAfter {
    fn emit(&self, _progress: &Progress) {
        if self.events.fetch_add(1, Ordering::SeqCst) + 1 >= self.limit
            && let Some(ctx) = self.ctx.get()
        {
            ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn unsupported_inputs_are_refused_and_limits_are_enforced() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let settings = loose(3.0, [1, 1, 1]);
    let unsupported = |result: qemicore_common::Result<scf::Ground>, needle: &str| match result {
        Err(QError::Unsupported { what, hint }) => {
            assert!(
                what.contains(needle) || hint.as_deref().is_some_and(|h| h.contains(needle)),
                "{what} / {hint:?}"
            );
        }
        other => panic!(
            "expected Unsupported({needle}), got {:?}",
            other.map(|g| g.converged)
        ),
    };
    // A hybrid on the PBE pseudopotentials without accepting the mismatch,
    // a meta-GGA, spinors, a cutoff below the source's hint.
    unsupported(
        scf::run(&ctx, &silicon, &Pbe0, &settings),
        "allow_functional_mismatch",
    );
    unsupported(scf::run(&ctx, &silicon, &Scan, &settings), "meta-GGA");
    let mut spinor = settings;
    spinor.spin = Spin::NonCollinear;
    unsupported(scf::run(&ctx, &silicon, &Pbe, &spinor), "non-collinear");
    let mut strict = settings;
    strict.allow_low_cutoff = false;
    unsupported(
        scf::run(&ctx, &silicon, &Pbe, &strict),
        "low hint for Si: 14 Ha",
    );
    // A wire, and a "slab" whose layers are 5.9 Bohr apart: slabs are
    // computed now, but this one has no vacuum for the dipole plane.
    let open = |periodic: [bool; 3]| {
        qemicore_pbc::Crystal::new(
            &ctx,
            common::fcc(10.26),
            periodic,
            vec![qemicore_pbc::Site {
                z: 14,
                fractional: [0.0; 3],
            }],
        )
        .unwrap()
    };
    unsupported(
        scf::run(&ctx, &open([true, false, false]), &Pbe, &settings),
        "periodic in all three",
    );
    unsupported(
        scf::run(&ctx, &open([true, true, false]), &Pbe, &settings),
        "dipole plane",
    );
    // Elements outside the bundled set, and data that is not norm-conserving.
    assert!(Species::bundled(&ctx, 26).is_err());
    let loaded = library::load(&ctx, library::COLLECTION, "Si").unwrap();
    for (key, value) in [
        ("is_paw", "T"),
        ("is_ultrasoft", "T"),
        ("has_so", "T"),
        ("pseudo_type", "USPP"),
    ] {
        let mut document = loaded.document().clone();
        document.payload.header.insert(key.into(), value.into());
        assert!(
            matches!(
                Species::from_document(&document),
                Err(QError::Unsupported { .. })
            ),
            "{key}"
        );
    }
    let mut document = loaded.document().clone();
    document
        .payload
        .arrays
        .get_mut("PP_BETA.5")
        .unwrap()
        .attributes
        .insert("angular_momentum".into(), "3".into());
    assert!(matches!(
        Species::from_document(&document),
        Err(QError::Unsupported { .. })
    ));
    // Malformed controls and inconsistent electron counts.
    for edit in [
        (|s: &mut Settings| s.max_iterations = 0) as fn(&mut Settings),
        |s| s.energy_tolerance = 0.0,
        |s| s.mixing.alpha = 1.5,
        |s| s.charge = 9.0,
        |s| s.charge = f64::NAN,
        |s| s.extra_bands = 100_000,
        |s| s.cutoff = Energy::hartree(-1.0),
        |s| {
            s.spin = Spin::Collinear {
                initial_moment: 2.0,
                fixed_moment: None,
            }
        },
        |s| {
            s.spin = Spin::Collinear {
                initial_moment: 40.0,
                fixed_moment: Some(40.0),
            }
        },
        |s| s.occupations = Occupations::Gaussian { width: -0.1 },
        |s| s.kmesh.divisions = [0, 1, 1],
    ] {
        let mut bad = settings;
        edit(&mut bad);
        assert!(scf::run(&ctx, &silicon, &Pbe, &bad).is_err(), "{bad:?}");
    }
    // Too few bands for the smearing.
    let mut narrow = settings;
    narrow.occupations = Occupations::FermiDirac { width: 0.2 };
    narrow.extra_bands = 0;
    assert!(matches!(
        scf::run(&ctx, &silicon, &Pbe, &narrow),
        Err(QError::InvalidInput { field, .. }) if field == "pw.extra_bands"
    ));
    // Memory admission.
    // Memory admission: 36 k points of 6 bands over ~3300 plane waves need
    // about 120 MB of wavefunction workspace, which a 64 MiB budget refuses
    // before any projector is built.
    let small = Ctx::new().with_memory_limit(64 << 20);
    let mut large = Settings::new(Energy::hartree(40.0), [4, 4, 4]);
    large.extra_bands = 2;
    assert!(matches!(
        scf::run(&small, &silicon, &Pbe, &large),
        Err(QError::MemoryExceeded { .. })
    ));
    // Cancellation before the run and inside the cycle (after the second
    // progress event, which is emitted once per self-consistency cycle).
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        scf::run(&cancelled, &silicon, &Pbe, &settings),
        Err(QError::Cancelled { .. })
    ));
    let sink = Arc::new(CancelAfter {
        events: AtomicU64::new(0),
        limit: 2,
        ctx: std::sync::OnceLock::new(),
    });
    let watched = Ctx::new().with_progress(sink.clone());
    sink.ctx.set(watched.clone()).unwrap();
    assert!(matches!(
        scf::run(&watched, &silicon, &Pbe, &settings),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(sink.events.load(Ordering::SeqCst), 2);
    // Non-convergence comes back with its history instead of an error.
    let mut short = settings;
    short.max_iterations = 3;
    let stopped = scf::run(&ctx, &silicon, &Pbe, &short).unwrap();
    assert!(!stopped.converged && stopped.history.len() == 3);
    assert!(stopped.warnings.iter().any(|w| w.contains("not reached")));
}
