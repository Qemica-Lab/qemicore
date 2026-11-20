//! Space-group reduction: the irreducible wedge against the full mesh, the
//! reciprocal-space symmetrisation against a real-space average, and the
//! forces a symmetry-breaking mesh produces without it.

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

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::{Functional, lda::Svwn, pbe::Pbe};
use qemicore_pbc::{Crystal, kpoints::Centering};
use qemicore_pw::{
    forces,
    hubbard::Shell,
    occupations::Occupations,
    scf::{self, Ground, Settings, Symmetry},
    stress, symmetry,
    system::System,
};

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings
}

fn converge(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
) -> Ground {
    let ground = scf::run(ctx, crystal, functional, settings).unwrap();
    assert!(ground.converged, "{:?}", ground.history.last());
    ground
}

/// Run with time reversal only and with the space group, and require the two
/// to agree in everything a symmetric mesh makes equal.
fn compare(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
    name: &str,
) -> (Ground, Ground) {
    let mut reduced = *settings;
    reduced.symmetry = Symmetry::SpaceGroup;
    let (mut full, mut wedge) = (None, None);
    let mut times = [std::time::Duration::ZERO; 2];
    std::thread::scope(|scope| {
        let (full, wedge) = (&mut full, &mut wedge);
        let (first, second) = times.split_at_mut(1);
        scope.spawn(move || {
            let start = std::time::Instant::now();
            *full = Some(converge(ctx, crystal, functional, settings));
            first[0] = start.elapsed();
        });
        scope.spawn(move || {
            let start = std::time::Instant::now();
            *wedge = Some(converge(ctx, crystal, functional, &reduced));
            second[0] = start.elapsed();
        });
    });
    let (full, wedge) = (full.unwrap(), wedge.unwrap());
    let reduction = wedge.reduction().unwrap();
    let applications = |g: &Ground| -> u64 { g.history.iter().map(|i| i.applications).sum() };
    println!(
        "{name}: {} → {} k points with {} of {} operations; E = {:.10} / {:.10}; Hamiltonian applications {} → {} ({:.1}×), wall {:?} → {:?}",
        full.kpoints.len(),
        wedge.kpoints.len(),
        reduction.operations().len(),
        reduction.detected(),
        full.energies.total,
        wedge.energies.total,
        applications(&full),
        applications(&wedge),
        applications(&full) as f64 / applications(&wedge) as f64,
        times[0],
        times[1],
    );
    assert!(full.reduction().is_none());
    assert!(wedge.kpoints.len() < full.kpoints.len());
    let weights: f64 = wedge.kpoints.iter().map(|k| k.weight).sum();
    assert!((weights - 1.0).abs() < 1e-14);
    assert!((full.energies.total - wedge.energies.total).abs() < 1e-9);
    assert!((full.energies.free - wedge.energies.free).abs() < 1e-9);
    assert!((full.energies.kinetic - wedge.energies.kinetic).abs() < 1e-7);
    assert!((full.energies.nonlocal - wedge.energies.nonlocal).abs() < 1e-7);
    let largest = full.density[0]
        .iter()
        .zip(&wedge.density[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(largest < 1e-7, "density differs by {largest}");
    let (f, g) = (
        forces::run(ctx, &full).unwrap(),
        forces::run(ctx, &wedge).unwrap(),
    );
    for (a, b) in f.total.iter().zip(&g.total) {
        for x in 0..3 {
            assert!((a[x] - b[x]).abs() < 1e-7, "{a:?} vs {b:?}");
        }
    }
    if full.hubbard_potential().is_none() {
        let (s, t) = (
            stress::run(ctx, functional, &full).unwrap(),
            stress::run(ctx, functional, &wedge).unwrap(),
        );
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (s.total[a][b] - t.total[a][b]).abs() < 1e-8,
                    "{:?} vs {:?}",
                    s.total,
                    t.total
                );
                assert!((s.kinetic[a][b] - t.kinetic[a][b]).abs() < 1e-7);
                assert!((s.nonlocal[a][b] - t.nonlocal[a][b]).abs() < 1e-7);
            }
        }
    }
    (full, wedge)
}

/// Diamond silicon: the full octahedral group with its 24 nonsymmorphic
/// operations (translations by a quarter of the primitive vectors), which the
/// 12³ grid of a 2.2 Ha cutoff shares.
#[test]
fn diamond_silicon_from_the_irreducible_wedge_equals_the_full_mesh() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let (full, wedge) = compare(
        &ctx,
        &silicon,
        &Pbe,
        &tight(2.2, [2, 2, 2]),
        "Si diamond 2×2×2",
    );
    assert_eq!(full.system().grid().dims(), [12, 12, 12]);
    let reduction = wedge.reduction().unwrap();
    assert_eq!(
        (reduction.operations().len(), reduction.detected()),
        (48, 48)
    );
    assert_eq!(reduction.full_mesh(), 8);
    assert_eq!((full.kpoints.len(), wedge.kpoints.len()), (8, 3));
    let screw_or_glide = reduction
        .operations()
        .iter()
        .filter(|op| op.translation.iter().any(|w| (w - w.round()).abs() > 1e-9))
        .count();
    assert_eq!(screw_or_glide, 24);
    assert!(
        wedge
            .warnings
            .iter()
            .all(|w| !w.contains("symmetry operations"))
    );
    // Forces vanish identically, not just to convergence.
    let computed = forces::run(&ctx, &wedge).unwrap();
    assert!(computed.total.iter().flatten().all(|x| x.abs() < 1e-14));

    // The reciprocal-space symmetrisation with its translation phases against
    // the plain real-space average over the permuted grid points.
    let grid = wedge.system().grid();
    let n = grid.len();
    let field: Vec<f64> = (0..n)
        .map(|j| ((j * 2_654_435_761) % 1_000_003) as f64 / 1_000_003.0 - 0.5)
        .collect();
    let symmetrised = reduction.symmetrise(&ctx, grid, &field).unwrap();
    let mut expected = vec![0.0; n];
    for op in reduction.operations() {
        for i in 0..12_i64 {
            for j in 0..12_i64 {
                for k in 0..12_i64 {
                    // The point W f + w receives the value at f.
                    let source = [i, j, k];
                    let target: [usize; 3] = std::array::from_fn(|a| {
                        let moved: i64 = (0..3)
                            .map(|b| i64::from(op.rotation[a][b]) * source[b])
                            .sum::<i64>()
                            + (op.translation[a] * 12.0).round() as i64;
                        moved.rem_euclid(12) as usize
                    });
                    expected[(target[0] * 12 + target[1]) * 12 + target[2]] +=
                        field[((i * 12 + j) * 12 + k) as usize] / 48.0;
                }
            }
        }
    }
    let worst = symmetrised
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-13, "{worst}");
    // A symmetrised field is left alone by a second pass.
    let twice = reduction.symmetrise(&ctx, grid, &symmetrised).unwrap();
    assert!(
        twice
            .iter()
            .zip(&symmetrised)
            .all(|(a, b)| (a - b).abs() < 1e-13)
    );
    assert!(reduction.symmetrise(&ctx, grid, &field[1..]).is_err());

    // Cancellation and the memory budget are honoured.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        symmetry::run(&cancelled, &silicon, [12; 3], tight(2.2, [2, 2, 2]).kmesh),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        reduction.symmetrise(&cancelled, grid, &field),
        Err(QError::Cancelled { .. })
    ));
    let small = Ctx::new().with_memory_limit(1 << 10);
    assert!(matches!(
        reduction.symmetrise(&small, grid, &field),
        Err(QError::MemoryExceeded { .. })
    ));
    // The reduction is the same when asked for directly.
    let direct = symmetry::run(&ctx, &silicon, [12; 3], tight(2.2, [2, 2, 2]).kmesh).unwrap();
    assert_eq!(&direct, reduction);
    assert_eq!(direct.points().len(), 3);
    assert!((direct.points().iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-15);

    // The symmetrisation is parallel over grid points and bitwise independent
    // of the thread count.
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| reduction.symmetrise(&ctx, grid, &field).unwrap());
    assert!(
        single
            .iter()
            .zip(&symmetrised)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// fcc aluminium, a metal: the free energy, the Fermi level and the stress of
/// the wedge are those of the full mesh.
#[test]
fn smeared_aluminium_from_the_irreducible_wedge_equals_the_full_mesh() {
    let ctx = Ctx::new();
    let aluminium = common::crystal(&ctx, common::fcc(7.6), &[(13, [0.0; 3])]);
    let mut settings = tight(3.0, [2, 2, 2]);
    settings.extra_bands = 4;
    settings.occupations = Occupations::Cold { width: 0.03 };
    let (full, wedge) = compare(&ctx, &aluminium, &Svwn, &settings, "Al fcc 2×2×2");
    assert_eq!(wedge.reduction().unwrap().operations().len(), 48);
    assert_eq!((full.kpoints.len(), wedge.kpoints.len()), (8, 3));
    assert!((full.fermi_levels[0] - wedge.fermi_levels[0]).abs() < 1e-8);
    assert!(full.energies.entropy.abs() > 1e-5);
    assert!((full.energies.entropy - wedge.energies.entropy).abs() < 1e-8);
}

/// Silicon with one atom moved along the bond keeps a threefold axis and three
/// mirrors: six operations, nonzero forces along the axis, a stress with shear.
/// A Hubbard shell on both atoms brings the occupation matrices into the
/// symmetrisation.
#[test]
fn displaced_silicon_from_the_irreducible_wedge_equals_the_full_mesh() {
    let ctx = Ctx::new();
    let silicon = common::crystal(
        &ctx,
        common::fcc(10.26),
        &[(14, [0.0; 3]), (14, [0.27, 0.27, 0.27])],
    );
    let settings = tight(2.2, [2, 2, 2]);
    let (_, wedge) = compare(&ctx, &silicon, &Pbe, &settings, "Si displaced 2×2×2");
    assert_eq!(wedge.reduction().unwrap().operations().len(), 6);
    let computed = forces::run(&ctx, &wedge).unwrap();
    // Along the threefold axis: equal Cartesian components, and a real force.
    let force = computed.total[1];
    assert!(force[0].abs() > 1e-3);
    assert!((force[0] - force[1]).abs() < 1e-12 && (force[1] - force[2]).abs() < 1e-12);

    let mut with_u = settings;
    with_u.hubbard[0] = Some(Shell {
        z: 14,
        n: 3,
        l: 1,
        u: 0.1,
    });
    let (full, wedge) = compare(&ctx, &silicon, &Pbe, &with_u, "Si displaced with U");
    assert!((full.energies.hubbard - wedge.energies.hubbard).abs() < 1e-8);
    for (a, b) in full.hubbard.iter().zip(&wedge.hubbard) {
        for (x, y) in a.matrices[0].iter().zip(&b.matrices[0]) {
            assert!((x - y).abs() < 1e-7);
        }
    }
}

/// A shifted 2×2×2 mesh on the fcc lattice does not have the lattice's
/// symmetry. Without symmetrisation ideal diamond then feels a force along the
/// bond; with it the force is gone. At 4 Ha the grid is 15³, which does not
/// carry the quarter translations, so only the 24 symmorphic operations are
/// used — and the run says so.
#[test]
fn symmetrisation_removes_the_force_a_shifted_mesh_puts_on_ideal_diamond() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = tight(4.0, [2, 2, 2]);
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.kmesh.centering = Centering::MonkhorstPack;
    let bare = converge(&ctx, &silicon, &Pbe, &settings);
    let broken = forces::run(&ctx, &bare).unwrap();
    settings.symmetry = Symmetry::SpaceGroup;
    let symmetric = converge(&ctx, &silicon, &Pbe, &settings);
    let restored = forces::run(&ctx, &symmetric).unwrap();
    println!(
        "shifted mesh: force on the first atom {:?} without symmetrisation, {:?} with",
        broken.total[0], restored.total[0]
    );
    assert!(broken.total[0].iter().all(|x| x.abs() > 1e-5));
    assert!(restored.total.iter().flatten().all(|x| x.abs() < 1e-12));
    let reduction = symmetric.reduction().unwrap();
    assert_eq!(
        (reduction.operations().len(), reduction.detected()),
        (24, 48)
    );
    assert!(
        symmetric
            .warnings
            .iter()
            .any(|w| w.contains("24 of the crystal's 48 symmetry operations"))
    );
    assert_eq!((bare.kpoints.len(), symmetric.kpoints.len()), (4, 2));
    // The symmetrised quadrature is a different, more symmetric one: the
    // stress loses the shear the bare mesh gave it.
    let (s, t) = (
        stress::run(&ctx, &Pbe, &bare).unwrap(),
        stress::run(&ctx, &Pbe, &symmetric).unwrap(),
    );
    assert!(s.total[0][1].abs() > 1e-5);
    assert!(t.total[0][1].abs() < 1e-12 && (t.total[0][0] - t.total[2][2]).abs() < 1e-12);

    // Explicit k points have no mesh to reduce.
    let system = System::new(&ctx, &silicon, settings.cutoff, None).unwrap();
    assert!(matches!(
        scf::run_with(&ctx, system, &[([0.0; 3], 1.0)], &Pbe, &settings),
        Err(QError::Unsupported { .. })
    ));
}
