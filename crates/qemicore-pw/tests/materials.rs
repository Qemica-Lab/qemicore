//! Bands, densities of states, the equation of state and the convergence
//! ladder on real materials with the bundled pseudopotentials.
//!
//! Everything here runs far below the pseudopotentials' cutoff hints (silicon
//! at 4–5.5 Ha against a low hint of 14 Ha; carbon at 8–10 Ha against 37 Ha)
//! so that it finishes in seconds in debug. The assertions are therefore
//! qualitative physics with stated, loose brackets; the numbers printed beside
//! them are what this basis gives, not converged values. Literature values
//! quoted in messages are recalled, not imported, and are never asserted on.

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

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::{lda::Svwn, pbe::Pbe};
use qemicore_pbc::kpoints::Centering;
use qemicore_pw::{
    bands::{self, Bravais},
    dos, ladder,
    occupations::Occupations,
    scf::{self, Settings, Symmetry},
};

const EV: f64 = 27.211_386_245_988;

fn loose(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings
}

/// Special points are checked against their textbook Cartesian positions,
/// which do not depend on any primitive-vector convention: for fcc of
/// constant `a`, `|ΓX| = 2π/a`, `|ΓL| = (2π/a)(√3/2)`, `|ΓW| = (2π/a)(√5/2)`,
/// `|ΓK| = (2π/a)(3√2/4)`; for bcc `|ΓH| = 2π/a`, `|ΓN| = (2π/a)/√2`,
/// `|ΓP| = (2π/a)(√3/2)`; for hexagonal `|ΓM| = 2π/(a√3)`, `|ΓK| = 4π/(3a)`,
/// `|ΓA| = π/c`.
#[test]
fn special_points_sit_at_their_textbook_cartesian_distances() {
    let length = |lattice: &qemicore_pbc::Lattice, k: [f64; 3]| {
        let b = lattice.reciprocal_vectors();
        let cart: [f64; 3] = std::array::from_fn(|x| (0..3).map(|i| k[i] * b[i][x]).sum::<f64>());
        cart.iter().map(|x| x * x).sum::<f64>().sqrt()
    };
    let tau = std::f64::consts::TAU;
    let check = |lattice: qemicore_pbc::Lattice, bravais, expected: &[(&str, f64)]| {
        let points = bands::special_points(&lattice, bravais).unwrap();
        for (label, want) in expected {
            let k = points.iter().find(|(name, _)| name == label).unwrap().1;
            let got = length(&lattice, k);
            assert!(
                (got - want).abs() < 1e-12,
                "{bravais:?} {label}: {got} vs {want}"
            );
        }
    };
    let a = 7.3;
    check(
        common::cubic(a),
        Bravais::Cubic,
        &[
            ("X", tau / a / 2.0),
            ("M", tau / a / 2.0_f64.sqrt()),
            ("R", tau / a * 0.75_f64.sqrt()),
        ],
    );
    check(
        common::fcc(a),
        Bravais::FaceCentredCubic,
        &[
            ("X", tau / a),
            ("L", tau / a * 0.75_f64.sqrt()),
            ("W", tau / a * 1.25_f64.sqrt()),
            ("K", tau / a * 0.75 * 2.0_f64.sqrt()),
            ("U", tau / a * 0.75 * 2.0_f64.sqrt()),
        ],
    );
    let h = a / 2.0;
    check(
        common::lattice([[-h, h, h], [h, -h, h], [h, h, -h]]),
        Bravais::BodyCentredCubic,
        &[
            ("H", tau / a),
            ("N", tau / a / 2.0_f64.sqrt()),
            ("P", tau / a * 0.75_f64.sqrt()),
        ],
    );
    let c = 11.0;
    let r = a * 3.0_f64.sqrt() / 2.0;
    check(
        common::lattice([[h, -r, 0.0], [h, r, 0.0], [0.0, 0.0, c]]),
        Bravais::Hexagonal,
        &[
            ("M", tau / (a * 3.0_f64.sqrt())),
            ("K", 2.0 * tau / (3.0 * a)),
            ("A", tau / (2.0 * c)),
            (
                "L",
                ((tau / (a * 3.0_f64.sqrt())).powi(2) + (tau / (2.0 * c)).powi(2)).sqrt(),
            ),
            (
                "H",
                ((2.0 * tau / (3.0 * a)).powi(2) + (tau / (2.0 * c)).powi(2)).sqrt(),
            ),
        ],
    );
    // A lattice in another setting is refused rather than mislabelled.
    assert!(bands::special_points(&common::cubic(a), Bravais::FaceCentredCubic).is_err());
    assert!(bands::special_points(&common::fcc(a), Bravais::Hexagonal).is_err());
    // The standard path visits every leg with shared end points.
    let path = bands::path(&common::fcc(a), Bravais::FaceCentredCubic, 3).unwrap();
    assert_eq!(path.len(), (9 * 3 + 1) + (3 + 1));
    assert_eq!(path[0], [0.0; 3]);
    assert_eq!(path[3], [0.5, 0.0, 0.5]);
    assert!(bands::path(&common::fcc(a), Bravais::FaceCentredCubic, 0).is_err());
}

/// Silicon is an insulator whose conduction minimum lies along Γ–X, not at Γ;
/// the valence maximum is at Γ and threefold degenerate; the integrated
/// density of states at mid-gap is the electron count.
#[test]
fn silicon_is_an_insulator_with_an_indirect_gap_and_eight_electrons_below_it() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let mut settings = loose(5.0, [2, 2, 2]);
    settings.kmesh.centering = Centering::Gamma;
    settings.extra_bands = 1;
    // The irreducible wedge of this symmetric mesh is the full mesh
    // (tests/symmetry.rs) at a third of the k points.
    settings.symmetry = Symmetry::SpaceGroup;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    // Γ → X in six steps.
    let path: Vec<[f64; 3]> = (0..=6)
        .map(|i| {
            let t = f64::from(i) / 6.0;
            [0.5 * t, 0.0, 0.5 * t]
        })
        .collect();
    let computed = bands::run(&ctx, &ground, &path, 6).unwrap();
    assert!(computed.largest_residual < ground.settings().davidson.tolerance);
    assert!((computed.distance[6] - std::f64::consts::TAU / 10.26).abs() < 1e-12);
    let levels: Vec<Vec<f64>> = computed.eigenvalues.iter().map(|k| k[0].clone()).collect();
    let gap = bands::gap(&levels, 4).unwrap();
    println!(
        "Si at 5 Ha: indirect gap {:.3} eV (valence maximum at path point {}, conduction minimum at {}), direct gap at Γ {:.3} eV",
        gap.indirect * EV,
        gap.valence_maximum.1,
        gap.conduction_minimum.1,
        (levels[0][4] - levels[0][3]) * EV
    );
    println!(
        "  recalled literature, not asserted: PBE indirect gap about 0.6 eV, minimum near 0.85 ΓX; experiment 1.17 eV"
    );
    assert!(!gap.is_metal() && gap.is_indirect());
    assert_eq!(gap.valence_maximum.1, 0, "the valence maximum is at Γ");
    assert!(
        (3..=6).contains(&gap.conduction_minimum.1),
        "the conduction minimum is towards X"
    );
    assert!(
        gap.indirect * EV > 0.2 && gap.indirect * EV < 1.5,
        "{}",
        gap.indirect * EV
    );
    assert!(
        levels[0][4] - levels[0][3] > gap.indirect + 0.03,
        "the gap at Γ is the larger one"
    );
    // Γ'25: the top three valence bands are degenerate at Γ; at X bands pair up.
    assert!((levels[0][3] - levels[0][1]).abs() < 1e-6);
    assert!(
        (levels[6][1] - levels[6][0]).abs() < 1e-6 && (levels[6][3] - levels[6][2]).abs() < 1e-6
    );
    // Bands at a mesh point reproduce the self-consistent eigenvalues there.
    let mesh_point = ground.kpoints[1].fractional;
    let again = bands::run(&ctx, &ground, &[mesh_point], 5).unwrap();
    for (a, b) in again.eigenvalues[0][0]
        .iter()
        .zip(&ground.kpoints[1].eigenvalues[0])
    {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }

    // Density of states from the self-consistent mesh.
    let eigenvalues: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    let weights: Vec<f64> = ground.kpoints.iter().map(|k| k.weight).collect();
    let mesh_levels: Vec<Vec<f64>> = eigenvalues.iter().map(|k| k[0].clone()).collect();
    let mesh_gap = bands::gap(&mesh_levels, 4).unwrap();
    let middle = 0.5 * (mesh_gap.valence_maximum.0 + mesh_gap.conduction_minimum.0);
    let low = mesh_levels
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min)
        - 0.2;
    let points = 4001;
    let computed = dos::run(&ctx, &eigenvalues, &weights, 0.002, (low, middle), points).unwrap();
    let at_gap = computed.integrated[0][points - 1];
    assert!((at_gap - 8.0).abs() < 1e-6, "{at_gap}");
    assert!(
        computed.density[0][points - 1] < 1e-6,
        "no states at mid-gap"
    );
    // The analytic integral agrees with a trapezoid sum of the broadened curve.
    let step = computed.energies[1] - computed.energies[0];
    let trapezoid: f64 = computed.density[0]
        .windows(2)
        .map(|w| 0.5 * (w[0] + w[1]) * step)
        .sum();
    assert!((trapezoid - at_gap).abs() < 1e-6, "{trapezoid} vs {at_gap}");
    assert!(dos::run(&ctx, &eigenvalues, &weights, 0.0, (low, middle), points).is_err());
    assert!(
        dos::run(
            &ctx,
            &eigenvalues,
            &weights[1..],
            0.01,
            (low, middle),
            points
        )
        .is_err()
    );
    assert!(dos::run(&ctx, &eigenvalues, &weights, 0.01, (middle, low), points).is_err());
    assert!(
        dos::run(
            &ctx,
            &eigenvalues,
            &weights,
            0.01,
            (low, middle),
            dos::MAX_POINTS + 1
        )
        .is_err()
    );
    assert!(bands::run(&ctx, &ground, &[], 6).is_err());
    assert!(bands::run(&ctx, &ground, &path, 100_000).is_err());
}

/// Aluminium has states at its Fermi level.
#[test]
fn aluminium_has_a_finite_density_of_states_at_the_fermi_level() {
    let ctx = Ctx::new();
    let aluminium = common::crystal(&ctx, common::fcc(7.6), &[(13, [0.0; 3])]);
    let mut settings = loose(4.0, [3, 3, 3]);
    settings.extra_bands = 5;
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    // An odd mesh is Γ-centred and symmetric: 4 irreducible points stand for 14.
    settings.symmetry = Symmetry::SpaceGroup;
    let ground = scf::run(&ctx, &aluminium, &Svwn, &settings).unwrap();
    assert!(ground.converged);
    let eigenvalues: Vec<Vec<Vec<f64>>> = ground
        .kpoints
        .iter()
        .map(|k| k.eigenvalues.clone())
        .collect();
    let weights: Vec<f64> = ground.kpoints.iter().map(|k| k.weight).collect();
    let fermi = ground.fermi_levels[0];
    let computed = dos::run(
        &ctx,
        &eigenvalues,
        &weights,
        0.02,
        (fermi - 0.6, fermi),
        601,
    )
    .unwrap();
    let at_fermi = computed.density[0][600];
    println!(
        "Al: g(E_F) = {at_fermi:.3} states/Ha/cell, N(E_F) = {:.6}",
        computed.integrated[0][600]
    );
    assert!(at_fermi > 1.0, "{at_fermi}");
    // Same broadening as the smearing: the integrated curve at E_F is the electron count.
    assert!((computed.integrated[0][600] - 3.0).abs() < 1e-8);
    // The bottom of the band is a free-electron-like parabola about 0.4 Ha below E_F.
    let bottom = eigenvalues
        .iter()
        .map(|k| k[0][0])
        .fold(f64::INFINITY, f64::min);
    assert!(
        fermi - bottom > 0.25 && fermi - bottom < 0.6,
        "{}",
        fermi - bottom
    );
}

/// The energy–volume curve of silicon has its minimum near the experimental
/// lattice constant. The bracket is ±5 %: PBE itself overestimates by about
/// 0.7 %, and a 5 Ha basis that changes size with the cell adds a Pulay bias.
/// (At the source's normal cutoff of 18 Ha with a 4×4×4 mesh, an optimised
/// build measured 5.482 Å and 94 GPa.)
#[test]
fn the_silicon_equation_of_state_has_its_minimum_near_the_experimental_lattice_constant() {
    let ctx = Ctx::new();
    let constants = [10.0, 10.3, 10.6];
    let energies: Vec<f64> = constants
        .iter()
        .map(|&a| {
            let ground = scf::run(
                &ctx,
                &common::diamond(&ctx, 14, a),
                &Pbe,
                &loose(5.0, [2, 2, 2]),
            )
            .unwrap();
            assert!(ground.converged);
            ground.energies.total
        })
        .collect();
    // The middle point is the lowest, and the parabola through the three
    // locates the minimum.
    let (e0, e1, e2) = (energies[0], energies[1], energies[2]);
    assert!(e1 < e0 && e1 < e2, "{energies:?}");
    let h = 0.3;
    let minimum = constants[1] - h * (e2 - e0) / (2.0 * (e2 - 2.0 * e1 + e0));
    let curvature = (e2 - 2.0 * e1 + e0) / (h * h);
    // Bulk modulus from E(a) of the two-atom cell: V = a³/4, B = V E''(V) = (4/(9a)) E''(a).
    let bulk = 4.0 / (9.0 * minimum) * curvature * 29_421.02;
    println!("Si at 5 Ha, 2×2×2: E(a) = {energies:?}");
    println!(
        "  minimum at a = {minimum:.3} Bohr = {:.3} Å, bulk modulus {bulk:.0} GPa",
        minimum * 0.529_177_210_903
    );
    println!(
        "  recalled literature, not asserted: experiment 5.431 Å and 99 GPa; converged PBE about 5.47 Å and 89 GPa"
    );
    let experiment = 5.431 / 0.529_177_210_903;
    assert!(
        (minimum / experiment - 1.0).abs() < 0.05,
        "{minimum} vs {experiment}"
    );
    assert!(bulk > 40.0 && bulk < 200.0, "{bulk}");
}

/// Diamond: a second element, a harder pseudopotential, the same physics.
#[test]
fn diamond_is_an_insulator_and_its_energy_falls_with_cutoff() {
    let ctx = Ctx::new();
    let diamond = common::diamond(&ctx, 6, 6.74);
    let mut previous = f64::INFINITY;
    for cutoff in [8.0, 10.0] {
        let mut settings = loose(cutoff, [2, 2, 2]);
        settings.extra_bands = 1;
        let ground = scf::run(&ctx, &diamond, &Pbe, &settings).unwrap();
        assert!(ground.converged);
        assert!(ground.energies.total < previous);
        previous = ground.energies.total;
        let levels: Vec<Vec<f64>> = ground
            .kpoints
            .iter()
            .map(|k| k.eigenvalues[0].clone())
            .collect();
        let gap = bands::gap(&levels, 4).unwrap();
        println!(
            "C at {cutoff} Ha: E = {:.6} Ha, gap on the mesh {:.2} eV",
            ground.energies.total,
            gap.indirect * EV
        );
        assert!(gap.indirect * EV > 2.0, "{}", gap.indirect * EV);
    }
}

/// The ladder reports exactly the differences of independently computed free
/// energies, in meV per atom, and refuses what it cannot stand behind.
#[test]
fn the_convergence_ladder_reports_measured_differences_in_mev_per_atom() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let base = loose(3.0, [2, 2, 1]);
    let rungs = [
        (Energy::hartree(3.0), [2, 2, 1]),
        (Energy::hartree(3.0), [2, 2, 2]),
        (Energy::hartree(4.0), [2, 2, 2]),
    ];
    let computed = ladder::run(&ctx, &silicon, &Pbe, &base, &rungs).unwrap();
    assert_eq!(computed.atoms, 2);
    assert_eq!(computed.rungs.len(), 3);
    assert!((ladder::mev_per_hartree() - 27_211.386_245_988).abs() < 1e-6);
    let mut direct = Vec::new();
    for (cutoff, divisions) in rungs {
        let mut settings = base;
        settings.cutoff = cutoff;
        settings.kmesh.divisions = divisions;
        let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
        direct.push((ground.energies.free, ground.history.len()));
    }
    // The first rung is a cold run, bit for bit. The later rungs start from
    // the rung before them and agree with independent cold runs to the
    // self-consistency tolerance of the settings (1e-8 Ha on the energy),
    // in no more cycles.
    assert_eq!(computed.rungs[0].free.to_bits(), direct[0].0.to_bits());
    assert!(!computed.rungs[0].warm && computed.rungs[1].warm && computed.rungs[2].warm);
    for i in 0..3 {
        assert!((computed.rungs[i].free - direct[i].0).abs() < 1e-7);
        // The reported differences are exactly those of the ladder's own rungs.
        let own = (computed.rungs[i].free - computed.rungs[2].free) * 27_211.386_245_988 / 2.0;
        assert!((computed.from_last_mev_per_atom[i] - own).abs() < 1e-9);
        let from_last = (direct[i].0 - direct[2].0) * 27_211.386_245_988 / 2.0;
        assert!((computed.from_last_mev_per_atom[i] - from_last).abs() < 2e-3);
    }
    for i in 0..2 {
        let own = (computed.rungs[i + 1].free - computed.rungs[i].free) * 27_211.386_245_988 / 2.0;
        assert!((computed.steps_mev_per_atom[i] - own).abs() < 1e-9);
        let step = (direct[i + 1].0 - direct[i].0) * 27_211.386_245_988 / 2.0;
        assert!((computed.steps_mev_per_atom[i] - step).abs() < 2e-3);
        assert!(
            computed.rungs[i + 1].cycles <= direct[i + 1].1,
            "a warm rung must not take more cycles than its cold run"
        );
    }
    println!(
        "Si ladder: {:?}\n  steps {:?} meV/atom; cold cycles {:?}",
        computed.rungs,
        computed.steps_mev_per_atom,
        direct.iter().map(|d| d.1).collect::<Vec<_>>()
    );
    // The cutoff step lowers the energy; the mesh step is a real change too.
    assert!(computed.steps_mev_per_atom[1] < 0.0);
    assert!(computed.steps_mev_per_atom[0].abs() > 1.0);
    assert!(computed.rungs[1].kpoints > computed.rungs[0].kpoints);
    assert!(computed.rungs[2].plane_waves > computed.rungs[1].plane_waves);
    assert!(ladder::run(&ctx, &silicon, &Pbe, &base, &rungs[..1]).is_err());
    let mut short = base;
    short.max_iterations = 2;
    assert!(ladder::run(&ctx, &silicon, &Pbe, &short, &rungs).is_err());
}
