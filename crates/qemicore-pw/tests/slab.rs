//! Slab cells and the dipole correction.
//!
//! The correction's energy and force are checked where the answer is known
//! exactly and independently: for point charges, against the two-dimensional
//! Ewald sum of `qemicore_pbc`. In the density-functional setting the checks
//! are identities that hold at any basis — a variational sandwich, finite
//! differences, the potential step — plus the convergence of the dipole
//! moment with vacuum thickness. Total energies at different cell heights are
//! *not* compared: at the cutoffs a debug-mode suite can afford (3 Ha, against
//! pseudopotential hints of 32–37 Ha) the plane-wave set changes with the
//! height and moves the energy by more than the dipole term does.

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

use std::f64::consts::PI;

use qemicore_common::{
    QError,
    ctx::Ctx,
    units::{Charge, Energy, Length},
};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{
    Crystal, Site,
    ewald::{self, ChargePolicy},
};
use qemicore_pw::{
    dipole, forces,
    scf::{self, Ground, Settings, Symmetry},
    stress,
};

const AREA_SIDE: f64 = 5.0;

/// A square cell of side 5 Bohr and height `height`, open along the third
/// lattice vector, with atoms at the given heights above the cell origin.
fn slab(ctx: &Ctx, height: f64, atoms: &[(u32, f64)]) -> Crystal {
    Crystal::new(
        ctx,
        common::lattice([
            [AREA_SIDE, 0.0, 0.0],
            [0.0, AREA_SIDE, 0.0],
            [0.0, 0.0, height],
        ]),
        [true, true, false],
        atoms
            .iter()
            .map(|&(z, h)| Site {
                z,
                fractional: [0.0, 0.0, h / height],
            })
            .collect(),
    )
    .unwrap()
}

/// Li below H: a strongly polar layer. Heights are multiples of the grid
/// spacing 19/32 Bohr that the 19 and 28.5 Bohr cells share at 3 Ha.
fn lithium_hydride(ctx: &Ctx, height: f64, shift: f64) -> Crystal {
    let step = 19.0 / 32.0;
    slab(ctx, height, &[(3, 12.0 * step), (1, 17.0 * step + shift)])
}

fn settings(corrected: bool) -> Settings {
    let mut settings = Settings::new(Energy::hartree(3.0), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.dipole_correction = corrected;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 120;
    settings
}

fn converge(ctx: &Ctx, crystal: &Crystal, settings: &Settings) -> Ground {
    let ground = scf::run(ctx, crystal, &Pbe, settings).unwrap();
    assert!(ground.converged, "{:?}", ground.history.last());
    ground
}

/// Point charges, where everything is known. The bulk (tin-foil) Ewald energy
/// of a neutral, polar set of charges in a cell of height `L`, plus
/// `2πM²/Ω`, must be the energy of the isolated slab, which
/// `qemicore_pbc::ewald` computes by an entirely different (two-dimensional)
/// sum; and the bulk forces plus `−(4πM/Ω) q n̂` must be the slab forces. The
/// corrected numbers agree at every height to the exponentially small
/// interaction of the laterally varying fields, while the uncorrected ones
/// approach the slab limit only as `1/L`.
#[test]
fn the_correction_turns_the_bulk_ewald_sum_into_the_slab_sum_at_every_height() {
    let ctx = Ctx::new();
    let side = 6.0;
    // Charges and positions (Cartesian, Bohr): not symmetric in any way.
    let charges = [1.0, -0.6, -0.9, 0.5];
    let positions = [
        [0.3, 0.4, 5.0],
        [2.1, 4.4, 6.3],
        [4.0, 1.7, 7.9],
        [5.2, 3.3, 4.1],
    ];
    let sum = |height: f64, periodic: [bool; 3]| {
        let crystal = Crystal::new(
            &ctx,
            common::lattice([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, height]]),
            periodic,
            positions
                .iter()
                .map(|p| Site {
                    z: 1,
                    fractional: [p[0] / side, p[1] / side, p[2] / height],
                })
                .collect(),
        )
        .unwrap();
        let width = 0.6 * (side * side * height).cbrt();
        let result = ewald::compute(
            &ctx,
            &crystal,
            &charges.map(Charge::elementary),
            ewald::Settings {
                screening_length: Length::bohr(width),
                real_cutoff: Length::bohr(6.5 * width),
                reciprocal_cutoff: Energy::hartree(84.5 / (width * width)),
                charge_policy: ChargePolicy::RequireNeutral,
                max_real_trials: 200_000_000,
                max_reciprocal_trials: 200_000_000,
            },
        )
        .unwrap();
        (
            result.components().total.as_hartree(),
            result.forces().to_vec(),
        )
    };
    // The dipole about any origin: the set is neutral.
    let moment: f64 = charges.iter().zip(&positions).map(|(q, p)| q * p[2]).sum();
    assert!(moment.abs() > 1.0, "the model must be polar: {moment}");
    let (slab_energy, slab_forces) = sum(40.0, [true, true, false]);
    let mut uncorrected_errors = Vec::new();
    for height in [16.0, 24.0, 36.0] {
        let (bulk_energy, bulk_forces) = sum(height, [true; 3]);
        let (energy, field) = dipole::energy_and_field(side * side * height, moment);
        assert!((energy - 2.0 * PI * moment * moment / (side * side * height)).abs() < 1e-15);
        let corrected = bulk_energy + energy;
        println!(
            "L = {height}: bulk − slab = {:.3e}, corrected − slab = {:.3e}",
            bulk_energy - slab_energy,
            corrected - slab_energy
        );
        // What is left is the interaction of the laterally varying fields
        // across the vacuum, which decays as exp(−2π·gap/a) with the gap
        // L − 3.8 Bohr, plus the accuracy of the two sums themselves.
        let residual = (-2.0 * PI * (height - 3.8) / side).exp() + 2e-9;
        assert!((corrected - slab_energy).abs() < residual, "{height}");
        uncorrected_errors.push(bulk_energy - slab_energy);
        for ((bulk, isolated), charge) in bulk_forces.iter().zip(&slab_forces).zip(charges) {
            assert!(
                (bulk[0] - isolated[0]).abs() < residual
                    && (bulk[1] - isolated[1]).abs() < residual
            );
            assert!(
                (bulk[2] + field * charge - isolated[2]).abs() < residual,
                "{height}"
            );
            assert!(
                (bulk[2] - isolated[2]).abs() > 1e-3,
                "the bare force is wrong"
            );
        }
    }
    // The bare energy is below the slab's by 2πM²/(A L): an error that
    // shrinks only in proportion to 1/L.
    assert!(uncorrected_errors[0] < -1e-2);
    assert!((uncorrected_errors[0] * 16.0 - uncorrected_errors[2] * 36.0).abs() < 1e-4);
}

/// A mirror-symmetric layer has no dipole: the correction is exactly absent
/// and the corrected run is the uncorrected one.
#[test]
fn a_symmetric_slab_has_no_dipole_and_no_correction() {
    let ctx = Ctx::new();
    // Two hydrogen atoms mirrored about the grid plane in the middle of the cell.
    let crystal = slab(&ctx, 19.0, &[(1, 9.5 - 0.7), (1, 9.5 + 0.7)]);
    let corrected = converge(&ctx, &crystal, &settings(true));
    let bare = converge(&ctx, &crystal, &settings(false));
    let profile = dipole::run(&ctx, &corrected).unwrap();
    println!(
        "symmetric slab: M = {:e}, E_dip = {:e}, ΔE = {:e}",
        corrected.dipole.unwrap(),
        corrected.energies.dipole,
        corrected.energies.total - bare.energies.total
    );
    // Zero by symmetry, to the convergence of the density.
    assert!(corrected.dipole.unwrap().abs() < 1e-6);
    assert!(corrected.energies.dipole < 1e-13 && profile.step.abs() < 1e-6);
    assert!((corrected.energies.total - bare.energies.total).abs() < 1e-10);
    assert_eq!(bare.energies.dipole, 0.0);
    let computed = forces::run(&ctx, &corrected).unwrap();
    assert!(computed.dipole.iter().flatten().all(|x| x.abs() < 1e-8));
    // The two atoms feel opposite forces along the normal and none in the plane.
    assert!((computed.total[0][2] + computed.total[1][2]).abs() < 1e-6);
    assert!(computed.total[0][0].abs() < 1e-8 && computed.total[0][1].abs() < 1e-8);
    // The vacuum plateaus on the two sides are at the same level.
    let count = profile.potential.len();
    assert!((profile.potential[2] - profile.potential[count - 2]).abs() < 1e-6);
    // The geometry the correction is built on.
    let geometry = corrected.system().slab().unwrap();
    assert_eq!(geometry.axis, 2);
    assert!((geometry.height - 19.0).abs() < 1e-12 && (geometry.area - 25.0).abs() < 1e-12);
    assert!((geometry.vacuum - 17.6).abs() < 1e-12 && geometry.plane.abs() < 1e-12);
    assert!((geometry.ion_dipole).abs() < 1e-12);
    assert!(
        bare.warnings
            .iter()
            .any(|w| w.contains("without the dipole correction"))
    );
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// A polar LiH layer at two cell heights, with and without the correction.
#[test]
fn an_asymmetric_slab_gets_a_flat_vacuum_a_potential_step_and_a_stable_dipole() {
    let ctx = Ctx::new();
    let heights = [19.0, 28.5];
    let mut runs: Vec<Option<Ground>> = vec![None, None, None, None];
    std::thread::scope(|scope| {
        for (slot, run) in runs.iter_mut().enumerate() {
            let ctx = &ctx;
            scope.spawn(move || {
                let crystal = lithium_hydride(ctx, heights[slot / 2], 0.0);
                *run = Some(converge(ctx, &crystal, &settings(slot % 2 == 0)));
            });
        }
    });
    let runs: Vec<Ground> = runs.into_iter().map(Option::unwrap).collect();
    let mut moments = Vec::new();
    for (index, &height) in heights.iter().enumerate() {
        let (corrected, bare) = (&runs[2 * index], &runs[2 * index + 1]);
        let volume = 25.0 * height;
        let (m_corrected, m_bare) = (corrected.dipole.unwrap(), bare.dipole.unwrap());
        println!(
            "LiH, L = {height}: M = {m_corrected:.6} corrected, {m_bare:.6} bare; E = {:.8} corrected, {:.8} bare; E_dip = {:.3e}",
            corrected.energies.total, bare.energies.total, corrected.energies.dipole
        );
        // Li⁺ below H⁻: the dipole points down, and the periodic field
        // (which the bare run keeps) polarises the layer further.
        assert!(m_corrected < -0.2 && m_bare < m_corrected);
        assert!(
            (corrected.energies.dipole - 2.0 * PI * m_corrected * m_corrected / volume).abs()
                < 1e-12
        );
        assert_eq!(bare.energies.dipole, 0.0);
        let e = corrected.energies;
        let sum = e.kinetic + e.local + e.nonlocal + e.hartree + e.xc + e.ewald + e.dipole;
        assert!((sum - e.total).abs() < 1e-12);
        assert!((e.total - e.harris_foulkes).abs() < 1e-8);
        // Both runs minimise over the same orbitals: the bare one E₀[n], the
        // corrected one E₀[n] + 2πM[n]²/Ω. Each minimum bounds the other, so
        // 2πM_c²/Ω ≤ E_c − E_bare ≤ 2πM_bare²/Ω at any basis.
        let gap = corrected.energies.total - bare.energies.total;
        let lower = 2.0 * PI * m_corrected * m_corrected / volume;
        let upper = 2.0 * PI * m_bare * m_bare / volume;
        assert!(
            lower - 1e-8 < gap && gap < upper + 1e-8,
            "{lower} {gap} {upper}"
        );
        assert!(upper - lower > 1e-4, "the sandwich must be a real test");
        moments.push((m_corrected, m_bare));

        // Planar-averaged electron potential energy, averaged over two 2 Bohr
        // windows at each end of the cell that starts at the jump: the planes
        // farthest from the layer on either side. The lithium side is the
        // slower to flatten (its 2s tail), and the cutoff leaves a ripple.
        let profile = dipole::run(&ctx, corrected).unwrap();
        let bare_profile = dipole::run(&ctx, bare).unwrap();
        assert!(profile.corrected && !bare_profile.corrected);
        assert!((profile.dipole - m_corrected).abs() < 1e-12);
        assert!((profile.step + 4.0 * PI * m_corrected / 25.0).abs() < 1e-12);
        assert!(profile.plane_density < dipole::PLANE_DENSITY_LIMIT);
        let window = |p: &dipole::Profile, from: f64, to: f64| -> f64 {
            let picked: Vec<f64> = p
                .zeta
                .iter()
                .zip(&p.potential)
                .filter(|(z, _)| **z > from && **z < to)
                .map(|(_, v)| *v)
                .collect();
            assert!(picked.len() >= 3);
            mean(&picked)
        };
        let half = 0.5 * height;
        let below = [
            window(&profile, -half + 0.2, -half + 2.2),
            window(&profile, -half + 2.2, -half + 4.2),
        ];
        let above = [
            window(&profile, half - 2.2, half - 0.2),
            window(&profile, half - 4.2, half - 2.2),
        ];
        let step = above[0] - below[0];
        println!(
            "  vacuum levels below {below:?}, above {above:?}; step {step:.5} vs −4πM/A = {:.5}",
            profile.step
        );

        assert!(profile.step > 0.1, "the step must be large enough to test");
        // Flat on both sides, and stepping by −4πM/A across the layer.
        // In the 19 Bohr cell the lithium side has 8 Bohr of vacuum and is
        // still settling 2–4 Bohr from its end; in the 28.5 Bohr cell both
        // sides are flat to a hundredth of the step.
        let flat = if height > 20.0 { 0.01 } else { 0.06 };
        assert!((below[0] - below[1]).abs() < flat * profile.step);
        assert!((above[0] - above[1]).abs() < flat * profile.step);
        assert!((step - profile.step).abs() < 0.01 * profile.step);
        // Without the correction the same windows sit on a slope 4πM/Ω.
        let slope = (window(&bare_profile, half - 2.2, half - 0.2)
            - window(&bare_profile, half - 4.2, half - 2.2))
            / 2.0;
        let expected = 4.0 * PI * m_bare / volume;
        println!("  bare vacuum slope {slope:.6} vs 4πM/Ω = {expected:.6}");
        assert!((slope - expected).abs() < 0.2 * expected.abs());
    }
    // With the correction the dipole is the same at both heights; without it
    // the dipole is still drifting.
    let corrected_drift = (moments[0].0 - moments[1].0).abs();
    let bare_drift = (moments[0].1 - moments[1].1).abs();
    println!(
        "dipole drift from 19 to 28.5 Bohr: corrected {corrected_drift:.5}, bare {bare_drift:.5}"
    );
    assert!(corrected_drift < 0.05 * moments[1].0.abs());
    assert!(bare_drift > 5.0 * corrected_drift && bare_drift > 0.1);
}

/// Fourth-order central difference of `f` at zero with step `h`.
fn derivative(f: &(dyn Fn(f64) -> f64 + Sync), h: f64) -> f64 {
    let mut values = [0.0; 4];
    std::thread::scope(|scope| {
        for (value, factor) in values.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            scope.spawn(move || *value = f(factor * h));
        }
    });
    (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
}

#[test]
fn forces_on_a_corrected_slab_are_the_derivative_of_the_corrected_energy() {
    let ctx = Ctx::new();
    let ground = converge(&ctx, &lithium_hydride(&ctx, 19.0, 0.0), &settings(true));
    let computed = forces::run(&ctx, &ground).unwrap();
    let energy = |shift: f64| {
        converge(&ctx, &lithium_hydride(&ctx, 19.0, shift), &settings(true))
            .energies
            .total
    };
    let numeric = -derivative(&energy, 0.02);
    let analytic = computed.total[1][2];
    println!(
        "LiH slab, force on H along the normal: analytic {analytic:.9}, finite difference {numeric:.9}; dipole part {:.6}",
        computed.dipole[1][2]
    );
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 5e-6, "{analytic} vs {numeric}");
    // The sawtooth's field pushes the two ions by −(4πM/Ω) Z along the normal.
    let field = -4.0 * PI * ground.dipole.unwrap() / (25.0 * 19.0);
    assert!((computed.dipole[0][2] - 3.0 * field).abs() < 1e-12);
    assert!((computed.dipole[1][2] - field).abs() < 1e-12);
    assert!(
        computed.dipole[1][2].abs() > 1e-3,
        "the term must matter here"
    );
    assert!(computed.dipole.iter().all(|f| f[0] == 0.0 && f[1] == 0.0));
}

/// The space-group reduction on slabs. The mirror-symmetric H₂ layer has the
/// sixteen operations of its square cell, half of them reversing the normal
/// with a translation along the open direction, and its 2×2×1 mesh shrinks
/// from four points to three. The polar LiH layer keeps the fourfold axis and
/// its mirrors only — nothing reverses the normal, so the dipole survives the
/// symmetrisation. Energies, dipoles and forces are those without it.
#[test]
fn slabs_reduced_by_their_space_group_keep_energy_dipole_and_forces() {
    let ctx = Ctx::new();
    let hydrogen = slab(&ctx, 19.0, &[(1, 9.5 - 0.7), (1, 9.5 + 0.7)]);
    let polar = lithium_hydride(&ctx, 19.0, 0.0);
    let mut sampled = settings(true);
    sampled.kmesh.divisions = [2, 2, 1];
    let cases = [(&hydrogen, sampled), (&polar, settings(true))];
    let mut runs: Vec<Option<Ground>> = vec![None, None, None, None];
    std::thread::scope(|scope| {
        for (slot, run) in runs.iter_mut().enumerate() {
            let (ctx, cases) = (&ctx, &cases);
            scope.spawn(move || {
                let (crystal, mut settings) = cases[slot / 2];
                if slot % 2 == 1 {
                    settings.symmetry = Symmetry::SpaceGroup;
                }
                *run = Some(converge(ctx, crystal, &settings));
            });
        }
    });
    let runs: Vec<Ground> = runs.into_iter().map(Option::unwrap).collect();
    for (index, (operations, reversing, points)) in
        [(16, 8, (4, 3)), (8, 0, (1, 1))].into_iter().enumerate()
    {
        let (full, reduced) = (&runs[2 * index], &runs[2 * index + 1]);
        let reduction = reduced.reduction().unwrap();
        println!(
            "slab {index}: {} → {} k points with {} operations; E = {:.10} / {:.10}; M = {:e} / {:e}",
            full.kpoints.len(),
            reduced.kpoints.len(),
            reduction.operations().len(),
            full.energies.total,
            reduced.energies.total,
            full.dipole.unwrap(),
            reduced.dipole.unwrap()
        );
        assert_eq!(reduction.operations().len(), operations);
        let flips = reduction
            .operations()
            .iter()
            .filter(|op| op.rotation[2] == [0, 0, -1])
            .count();
        assert_eq!(flips, reversing);
        assert_eq!((full.kpoints.len(), reduced.kpoints.len()), points);
        assert!((full.energies.total - reduced.energies.total).abs() < 1e-9);
        assert!((full.dipole.unwrap() - reduced.dipole.unwrap()).abs() < 1e-6);
        let (f, g) = (
            forces::run(&ctx, full).unwrap(),
            forces::run(&ctx, reduced).unwrap(),
        );
        for (a, b) in f.total.iter().zip(&g.total) {
            assert!((a[2] - b[2]).abs() < 1e-7 && b[0].abs() < 1e-12 && b[1].abs() < 1e-12);
        }
    }
    // With the mirror in the group the dipole of the symmetric layer is zero
    // identically, not just to the convergence of the density.
    assert!(runs[1].dipole.unwrap().abs() < 1e-12);
    assert!(runs[3].dipole.unwrap() < -0.2);
    // A cancelled context stops the profile.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        dipole::run(&cancelled, &runs[3]),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn slabs_refuse_what_they_cannot_stand_behind() {
    let ctx = Ctx::new();
    let unsupported = |result: qemicore_common::Result<Ground>, needle: &str| match result {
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
    // A vacuum too thin for the jump: refused on the starting density.
    let thin = slab(&ctx, 8.0, &[(3, 2.0), (1, 5.0)]);
    unsupported(scf::run(&ctx, &thin, &Pbe, &settings(true)), "dipole plane");
    // A charged slab, with or without the correction.
    let layer = lithium_hydride(&ctx, 19.0, 0.0);
    for corrected in [true, false] {
        let mut charged = settings(corrected);
        charged.charge = 1.0;
        unsupported(scf::run(&ctx, &layer, &Pbe, &charged), "charged slab");
    }
    // Sampling along the open direction.
    let mut sampled = settings(true);
    sampled.kmesh.divisions = [1, 1, 2];
    assert!(matches!(
        scf::run(&ctx, &layer, &Pbe, &sampled),
        Err(QError::InvalidInput { .. })
    ));
    // A wire.
    let wire = Crystal::new(
        &ctx,
        common::cubic(8.0),
        [true, false, false],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )
    .unwrap();
    unsupported(scf::run(&ctx, &wire, &Pbe, &settings(true)), "wire");
    // No stress for a slab; no profile for a bulk cell.
    let mut quick = settings(true);
    quick.energy_tolerance = 1e-6;
    quick.density_tolerance = 1e-4;
    let ground = converge(&ctx, &slab(&ctx, 19.0, &[(1, 8.8), (1, 10.2)]), &quick);
    assert!(matches!(
        stress::run(&ctx, &Pbe, &ground),
        Err(QError::Unsupported { .. })
    ));
    let bulk = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.4; 3]), (1, [0.6; 3])]);
    let ground = converge(&ctx, &bulk, &quick);
    assert!(ground.dipole.is_none() && ground.system().slab().is_none());
    assert!(matches!(
        dipole::run(&ctx, &ground),
        Err(QError::InvalidInput { .. })
    ));
}
