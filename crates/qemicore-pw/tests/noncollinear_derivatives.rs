//! Forces, stress and bands of a non-collinear ground state, with and without
//! spin–orbit coupling, against what they must equal:
//!
//! - **forces**: central finite differences of the energy the spinor cycle
//!   computes, for the HCl⁺ cation with a tilted moment (the field in every
//!   Cartesian direction and the core correction in the local frame), for
//!   hydrogen chloride with spin–orbit coupling (the `j`-dependent
//!   projectors and the core correction of chlorine), and for the HCl⁺ cation
//!   with spin–orbit coupling and a moment along its axis (both together);
//! - **stress**: finite differences of the energy under a generic strain at
//!   a fixed set of plane waves, for an NH₂ radical with a tilted moment
//!   (PBE in the local frame) and for hydrogen chloride with spin–orbit
//!   coupling;
//! - **the collinear limit**: a moment along `z` without spin–orbit coupling
//!   gives the forces and stress of the collinear cycle;
//! - **bands**: the self-consistent levels at the mesh point, Kramers pairs at
//!   time-reversal-invariant momenta and `E(k) = E(−k)` for a non-magnetic
//!   state with spin–orbit coupling and no inversion centre, and for a
//!   magnetic one without spin–orbit coupling;
//! - **determinism**: bitwise identical on one and three threads.
//!
//! The systems are crude (small boxes at 3 Ha, far below the cutoff hints,
//! Γ only): the derivatives are compared with differences of the energy at
//! the same basis, which is what they are the derivatives of. A magnetic
//! state with spin–orbit coupling converges only where nothing turns its
//! moment (the anisotropy rotates a tilted moment a little each cycle, and
//! the cycle then stops at its iteration limit), hence the axial cation.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_pbc::{Crystal, Lattice};
use qemicore_pw::{
    bands, forces,
    noncollinear::{self, Ground, Options},
    scf::{self, Settings, Spin},
    stress,
};

fn tight(cutoff: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.spin = Spin::NonCollinear;
    settings.extra_bands = 1;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings
}

fn converge(ctx: &Ctx, crystal: &Crystal, settings: &Settings, options: &Options) -> Ground {
    let ground = noncollinear::run(ctx, crystal, &Pbe, settings, options).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

fn with_orbit(moments: Vec<[f64; 3]>) -> Options {
    let mut options = Options::new(moments);
    options.spin_orbit = true;
    options
}

/// The reference state, and the slope from the energies at `±h` (second
/// order) or `±h, ±2h` (fourth order), all run side by side.
fn energies_around<T: Send>(
    reference: &(dyn Fn() -> T + Sync),
    energy: &(dyn Fn(f64) -> f64 + Sync),
    h: f64,
    fourth_order: bool,
) -> (T, f64) {
    let factors: &[f64] = if fourth_order {
        &[1.0, -1.0, 2.0, -2.0]
    } else {
        &[1.0, -1.0]
    };
    let mut values = vec![0.0; factors.len()];
    let state = std::thread::scope(|scope| {
        for (value, &factor) in values.iter_mut().zip(factors) {
            scope.spawn(move || *value = energy(factor * h));
        }
        scope.spawn(reference).join().unwrap()
    });
    let slope = if fourth_order {
        (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
    } else {
        (values[0] - values[1]) / (2.0 * h)
    };
    (state, slope)
}

/// The Cartesian displacement per unit step of a fractional direction.
fn probe(lattice: Lattice, direction: [f64; 3]) -> [f64; 3] {
    let vectors = lattice.vectors_bohr();
    std::array::from_fn(|x| (0..3).map(|i| direction[i] * vectors[i][x]).sum::<f64>())
}

/// A force check: the scenario's crystal with atom `atom` moved by `step`
/// along the fractional `direction`.
struct ForceCase<'a> {
    crystal: &'a (dyn Fn(&Ctx, [f64; 3]) -> Crystal + Sync),
    lattice: Lattice,
    settings: Settings,
    options: Options,
    atom: usize,
    direction: [f64; 3],
    step: f64,
    fourth_order: bool,
}

fn check_force(case: &ForceCase<'_>) -> (Ground, forces::Forces) {
    let ctx = Ctx::new();
    let shifted = |step: f64| (case.crystal)(&ctx, case.direction.map(|d| d * step));
    let reference = || {
        let ground = converge(&ctx, &shifted(0.0), &case.settings, &case.options);
        let computed = forces::run_noncollinear(&ctx, &ground).unwrap();
        (ground, computed)
    };
    let energy = |step: f64| {
        converge(&ctx, &shifted(step), &case.settings, &case.options)
            .energies
            .free
    };
    let ((ground, computed), slope) =
        energies_around(&reference, &energy, case.step, case.fourth_order);
    let numeric = -slope;
    let cartesian = probe(case.lattice, case.direction);
    let atom = case.atom;
    let analytic: f64 = (0..3).map(|x| computed.total[atom][x] * cartesian[x]).sum();
    println!(
        "force along the probe: analytic {analytic:.9}, finite difference {numeric:.9}; ∫m = {:?}, ∫|m| = {:.4}",
        ground.magnetisation, ground.absolute_magnetisation
    );
    println!(
        "  parts: local {:?} nonlocal {:?} core {:?} ewald {:?}; net {:?}",
        computed.local[atom],
        computed.nonlocal[atom],
        computed.core[atom],
        computed.ewald[atom],
        computed.net
    );
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 1e-5, "{analytic} vs {numeric}");
    assert!(computed.hubbard.iter().flatten().all(|x| *x == 0.0));
    assert!(computed.dipole.iter().flatten().all(|x| *x == 0.0));
    (ground, computed)
}

fn oblique() -> Lattice {
    common::lattice([[6.0, 0.0, 0.0], [0.5, 6.3, 0.0], [-0.4, 0.3, 6.6]])
}

/// An NH₂ radical in the oblique box, nitrogen moved by `shift`.
fn amidogen(ctx: &Ctx, lattice: Lattice, shift: [f64; 3]) -> Crystal {
    common::crystal(
        ctx,
        lattice,
        &[
            (7, [0.5 + shift[0], 0.5 + shift[1], 0.5 + shift[2]]),
            (1, [0.66, 0.52, 0.47]),
            (1, [0.46, 0.66, 0.53]),
        ],
    )
}

/// One unpaired electron on nitrogen, its moment along a direction with
/// every Cartesian component.
fn tilted_radical() -> Options {
    Options::new(vec![[0.36, -0.288, 0.384], [0.0; 3], [0.0; 3]])
}

/// Hydrogen chloride in the oblique box (no inversion centre), chlorine moved
/// by `shift`.
fn hydrogen_chloride(ctx: &Ctx, lattice: Lattice, shift: [f64; 3]) -> Crystal {
    common::crystal(
        ctx,
        lattice,
        &[
            (1, [0.42, 0.45, 0.4]),
            (17, [0.55 + shift[0], 0.52 + shift[1], 0.6 + shift[2]]),
        ],
    )
}

/// HCl⁺ along `z` in a cubic box, hydrogen moved by `shift`.
fn axial_cation(ctx: &Ctx, shift: [f64; 3]) -> Crystal {
    common::crystal(
        ctx,
        common::cubic(6.0),
        &[
            (1, [0.5 + shift[0], 0.5 + shift[1], 0.33 + shift[2]]),
            (17, [0.5, 0.5, 0.58]),
        ],
    )
}

fn cation_settings() -> Settings {
    let mut settings = tight(3.0);
    settings.charge = 1.0;
    settings
}

/// The hole's moment along the molecular axis: the anisotropy exerts no
/// torque there, so the cycle converges.
fn axial_moment() -> Options {
    with_orbit(vec![[0.0; 3], [0.0, 0.0, 0.8]])
}

/// The HCl⁺ cation with a tilted moment, no spin–orbit coupling: the field
/// has every Cartesian component and chlorine's core correction moves
/// against the scalar potential of the local frame.
#[test]
fn forces_of_a_tilted_magnetic_cation_match_finite_differences() {
    let (ground, computed) = check_force(&ForceCase {
        crystal: &|ctx, shift| hydrogen_chloride(ctx, oblique(), shift),
        lattice: oblique(),
        settings: cation_settings(),
        options: Options::new(vec![[0.0; 3], [0.36, -0.288, 0.384]]),
        atom: 1,
        direction: [0.6, -0.3, 0.5],
        step: 5e-5,
        fourth_order: false,
    });
    assert!(ground.magnetisation.iter().all(|m| m.abs() > 0.4));
    for part in [&computed.local, &computed.nonlocal, &computed.core] {
        assert!(part[1].iter().any(|x| x.abs() > 1e-4), "{part:?}");
    }
}

/// Hydrogen chloride with spin–orbit coupling and no moment: the
/// `j`-dependent projectors of chlorine (spin-independent and `L·σ` parts)
/// and its core correction.
#[test]
fn forces_with_spin_orbit_coupling_match_finite_differences() {
    let (ground, computed) = check_force(&ForceCase {
        crystal: &|ctx, shift| hydrogen_chloride(ctx, oblique(), shift),
        lattice: oblique(),
        settings: tight(3.0),
        options: with_orbit(vec![[0.0; 3]; 2]),
        atom: 1,
        direction: [0.5, 0.4, -0.6],
        step: 5e-5,
        fourth_order: false,
    });
    assert!(ground.time_reversal_invariant());
    assert!(ground.spin_orbit().is_some_and(|o| !o.is_empty()));
    for part in [&computed.local, &computed.nonlocal, &computed.core] {
        assert!(part[1].iter().any(|x| x.abs() > 1e-4), "{part:?}");
    }
}

/// HCl⁺ with spin–orbit coupling and its moment along the axis: field,
/// `L·σ` projectors and core correction in one state, probed along the bond
/// (a sideways move would turn the moment).
#[test]
fn forces_of_a_magnetic_state_with_spin_orbit_coupling_match_finite_differences() {
    let (ground, _) = check_force(&ForceCase {
        crystal: &axial_cation,
        lattice: common::cubic(6.0),
        settings: cation_settings(),
        options: axial_moment(),
        atom: 0,
        direction: [0.0, 0.0, 1.0],
        step: 5e-5,
        fourth_order: false,
    });
    assert!(!ground.time_reversal_invariant());
    assert!((ground.magnetisation[2] - 1.0).abs() < 1e-3);
}

fn strained(lattice: Lattice, strain: [[f64; 3]; 3], step: f64) -> Lattice {
    let vectors = lattice.vectors_bohr();
    common::lattice(std::array::from_fn(|i| {
        std::array::from_fn(|x| {
            vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
        })
    }))
}

/// A symmetric strain with a trace, a shear in every plane and unequal axes.
const GENERIC: [[f64; 3]; 3] = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];

fn check_stress(
    crystal: &(dyn Fn(&Ctx, Lattice) -> Crystal + Sync),
    lattice: Lattice,
    settings: &Settings,
    options: &Options,
    step: f64,
    fourth_order: bool,
) -> stress::Stress {
    let ctx = Ctx::new();
    let mut settings = *settings;
    settings.reference_lattice = Some(lattice);
    let reference = || {
        let ground = converge(&ctx, &crystal(&ctx, lattice), &settings, options);
        stress::run_noncollinear(&ctx, &Pbe, &ground).unwrap()
    };
    let energy = |step: f64| {
        converge(
            &ctx,
            &crystal(&ctx, strained(lattice, GENERIC, step)),
            &settings,
            options,
        )
        .energies
        .free
    };
    let (computed, slope) = energies_around(&reference, &energy, step, fourth_order);
    let numeric = slope / lattice.volume_bohr3();
    let analytic: f64 = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| computed.total[i][j] * GENERIC[i][j])
        .sum();
    println!(
        "stress : strain  analytic {analytic:.10}  finite difference {numeric:.10}\n  kinetic {:?}\n  hartree {:?}\n  xc {:?}\n  local {:?}\n  nonlocal {:?}\n  ewald {:?}",
        computed.kinetic,
        computed.hartree,
        computed.xc,
        computed.local,
        computed.nonlocal,
        computed.ewald
    );
    for a in 0..3 {
        for b in 0..a {
            assert!(
                (computed.total[a][b] - computed.total[b][a]).abs() < 1e-9,
                "stress must be symmetric: {:?}",
                computed.total
            );
        }
    }
    assert!(analytic.abs() > 1e-5, "the strain must see a real stress");
    assert!((analytic - numeric).abs() < 2e-7, "{analytic} vs {numeric}");
    assert!(computed.exact_exchange.iter().flatten().all(|x| *x == 0.0));
    assert!(
        (computed.pressure
            + (computed.total[0][0] + computed.total[1][1] + computed.total[2][2]) / 3.0)
            .abs()
            < 1e-15
    );
    computed
}

/// NH₂ with a tilted moment under a generic strain: kinetic, Hartree, local,
/// nonlocal, Ewald, the gradient terms of PBE in the local frame and the core
/// form factor.
#[test]
fn stress_of_a_tilted_radical_matches_finite_differences() {
    check_stress(
        &|ctx, lattice| amidogen(ctx, lattice, [0.0; 3]),
        oblique(),
        &tight(3.0),
        &tilted_radical(),
        1e-4,
        false,
    );
}

/// Hydrogen chloride with spin–orbit coupling under a generic strain: the
/// strained `j`-dependent projectors.
#[test]
fn stress_with_spin_orbit_coupling_matches_finite_differences() {
    let computed = check_stress(
        &|ctx, lattice| hydrogen_chloride(ctx, lattice, [0.0; 3]),
        oblique(),
        &tight(3.0),
        &with_orbit(vec![[0.0; 3]; 2]),
        1e-4,
        false,
    );
    assert!(computed.nonlocal.iter().flatten().any(|x| x.abs() > 1e-5));
}

/// The moment of NH₂ along `z` without spin–orbit coupling is the collinear
/// doublet: the same forces and stress as the collinear cycle's.
#[test]
fn a_moment_along_z_gives_the_collinear_forces_and_stress() {
    let ctx = Ctx::new();
    let radical = amidogen(&ctx, oblique(), [0.0; 3]);
    let mut collinear = tight(3.0);
    collinear.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: Some(1.0),
    };
    let (reference, ground) = std::thread::scope(|scope| {
        let reference = scope.spawn(|| scf::run(&ctx, &radical, &Pbe, &collinear).unwrap());
        let ground = converge(
            &ctx,
            &radical,
            &tight(3.0),
            &Options::new(vec![[0.0, 0.0, 1.0], [0.0; 3], [0.0; 3]]),
        );
        (reference.join().unwrap(), ground)
    });
    assert!(reference.converged);
    println!(
        "collinear {:.10} Ha, spinor {:.10} Ha",
        reference.energies.total, ground.energies.total
    );
    assert!((ground.energies.total - reference.energies.total).abs() < 1e-8);
    let (f_ref, f_ncl) = (
        forces::run(&ctx, &reference).unwrap(),
        forces::run_noncollinear(&ctx, &ground).unwrap(),
    );
    let (s_ref, s_ncl) = (
        stress::run(&ctx, &Pbe, &reference).unwrap(),
        stress::run_noncollinear(&ctx, &Pbe, &ground).unwrap(),
    );
    let mut force_gap = 0.0_f64;
    for (a, b) in f_ref
        .total
        .iter()
        .chain(&f_ref.core)
        .flatten()
        .zip(f_ncl.total.iter().chain(&f_ncl.core).flatten())
    {
        force_gap = force_gap.max((a - b).abs());
    }
    let mut stress_gap = 0.0_f64;
    for (a, b) in s_ref
        .total
        .iter()
        .chain(&s_ref.xc)
        .flatten()
        .zip(s_ncl.total.iter().chain(&s_ncl.xc).flatten())
    {
        stress_gap = stress_gap.max((a - b).abs());
    }
    println!(
        "collinear against spinor: forces {force_gap:.2e} Ha/Bohr, stress {stress_gap:.2e} Ha/Bohr³"
    );
    assert!(force_gap < 1e-6, "{force_gap}");
    assert!(stress_gap < 1e-8, "{stress_gap}");
}

/// Hydrogen chloride in the oblique box (no inversion centre) with spin–orbit
/// coupling and no moment: the state is held time-reversal invariant, so its
/// bands at the mesh point are the self-consistent levels, every level at a
/// time-reversal-invariant momentum is a Kramers pair, and the bands at `k`
/// and `−k` coincide while the pairs split at a generic `k`.
#[test]
fn spinor_bands_reproduce_the_mesh_and_respect_kramers_and_time_reversal() {
    let ctx = Ctx::new();
    let mut settings = tight(3.0);
    settings.extra_bands = 2;
    let ground = converge(
        &ctx,
        &hydrogen_chloride(&ctx, oblique(), [0.0; 3]),
        &settings,
        &with_orbit(vec![[0.0; 3]; 2]),
    );
    assert!(ground.time_reversal_invariant());
    let count = 10;
    let k = [0.13, -0.21, 0.08];
    let computed = bands::run_noncollinear(
        &ctx,
        &ground,
        &[[0.0; 3], [0.5, 0.0, 0.0], k, k.map(|x| -x)],
        count,
    )
    .unwrap();
    assert!(computed.eigenvalues.iter().all(|e| e.len() == 1));
    let mesh = &ground.kpoints[0].eigenvalues[0];
    let gamma = &computed.eigenvalues[0][0];
    println!("Γ: self-consistent {mesh:?}\n   bands {gamma:?}");
    for (a, b) in gamma.iter().zip(mesh) {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    for point in [0, 1] {
        for pair in computed.eigenvalues[point][0].chunks_exact(2) {
            assert!((pair[0] - pair[1]).abs() < 1e-7, "k {point}: {pair:?}");
        }
    }
    for (a, b) in computed.eigenvalues[2][0]
        .iter()
        .zip(&computed.eigenvalues[3][0])
    {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }
    let mut splitting = 0.0_f64;
    for pair in computed.eigenvalues[2][0].chunks_exact(2) {
        splitting = splitting.max(pair[1] - pair[0]);
    }
    println!(
        "largest splitting of a pair at k: {splitting:.3e} Ha; largest residual {:.2e}",
        computed.largest_residual
    );
    assert!(splitting > 1e-6, "{splitting}");
    assert!(computed.largest_residual < settings.davidson.tolerance);
}

/// A tilted moment without spin–orbit coupling is a rotated collinear state:
/// spin is decoupled from the lattice, so `E(k) = E(−k)` still holds, and the
/// exchange field splits every spin pair. The occupied level at Γ is the
/// self-consistent one.
#[test]
fn spinor_bands_of_a_tilted_magnetic_atom_are_symmetric_under_k_to_minus_k() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.45, 0.5, 0.52])]);
    let ground = converge(
        &ctx,
        &atom,
        &tight(4.0),
        &Options::new(vec![[0.3, -0.2, 0.4]]),
    );
    let k = [0.13, -0.21, 0.08];
    let computed =
        bands::run_noncollinear(&ctx, &ground, &[[0.0; 3], k, k.map(|x| -x)], 4).unwrap();
    println!(
        "Γ: self-consistent {:?}, bands {:?}",
        ground.kpoints[0].eigenvalues[0], computed.eigenvalues[0][0]
    );
    let occupied = ground.kpoints[0].eigenvalues[0][0];
    assert!((computed.eigenvalues[0][0][0] - occupied).abs() < 1e-6);
    for (a, b) in computed.eigenvalues[1][0]
        .iter()
        .zip(&computed.eigenvalues[2][0])
    {
        assert!((a - b).abs() < 1e-7, "{a} vs {b}");
    }
    let levels = &computed.eigenvalues[1][0];
    assert!(levels[1] - levels[0] > 1e-3, "{levels:?}");
    assert!(computed.distance[1] > 0.0 && computed.distance[2] > computed.distance[1]);
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(work)
}

/// Forces, stress and bands of the magnetic HCl⁺ cation with spin–orbit
/// coupling, on one and on three threads.
#[test]
fn spinor_derivatives_are_bitwise_identical_on_one_and_three_threads() {
    let ctx = Ctx::new();
    let ground = converge(
        &ctx,
        &axial_cation(&ctx, [0.0; 3]),
        &cation_settings(),
        &axial_moment(),
    );
    let run = |threads| {
        in_pool(threads, || {
            (
                forces::run_noncollinear(&ctx, &ground).unwrap(),
                stress::run_noncollinear(&ctx, &Pbe, &ground).unwrap(),
                bands::run_noncollinear(&ctx, &ground, &[[0.0; 3], [0.1, 0.2, -0.1]], 8).unwrap(),
            )
        })
    };
    let (f1, s1, b1) = run(1);
    let (f3, s3, b3) = run(3);
    for (a, b) in f1.total.iter().flatten().zip(f3.total.iter().flatten()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in s1.total.iter().flatten().zip(s3.total.iter().flatten()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(f1, f3);
    assert_eq!(s1, s3);
    assert_eq!(b1, b3);
}

#[test]
fn unconverged_states_and_other_functionals_are_refused() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(7.0), &[(1, [0.45, 0.5, 0.52])]);
    let mut settings = tight(4.0);
    settings.max_iterations = 2;
    let options = Options::new(vec![[0.3, -0.2, 0.4]]);
    let ground = noncollinear::run(&ctx, &atom, &Pbe, &settings, &options).unwrap();
    assert!(!ground.converged);
    let invalid = |error: QError| match error {
        QError::InvalidInput { field, .. } => assert_eq!(field, "pw.ground"),
        other => panic!("{other:?}"),
    };
    invalid(forces::run_noncollinear(&ctx, &ground).unwrap_err());
    invalid(stress::run_noncollinear(&ctx, &Pbe, &ground).unwrap_err());
    invalid(bands::run_noncollinear(&ctx, &ground, &[[0.0; 3]], 2).unwrap_err());
    let converged = converge(&ctx, &atom, &tight(4.0), &options);
    match stress::run_noncollinear(&ctx, &Pbe0, &converged) {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains("PBE0"), "{what}"),
        other => panic!("{other:?}"),
    }
    match bands::run_noncollinear(&ctx, &converged, &[], 2) {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, "pw.kpoints"),
        other => panic!("{other:?}"),
    }
}

/// A stretched hydrogen pair, its first atom moved by `shift`.
fn hydrogen_pair(ctx: &Ctx, lattice: Lattice, shift: [f64; 3]) -> Crystal {
    common::crystal(
        ctx,
        lattice,
        &[
            (1, [0.47 + shift[0], 0.52 + shift[1], 0.26 + shift[2]]),
            (1, [0.53, 0.49, 0.74]),
        ],
    )
}

fn pair_lattice() -> Lattice {
    common::lattice([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 10.0]])
}

fn tilted_antiparallel() -> Options {
    let up = [0.36, -0.288, 0.384];
    Options::new(vec![up, up.map(|x| -x)])
}

/// Hydrogen atoms 4.8 Bohr apart with tilted antiparallel moments (a
/// broken-symmetry state, about 0.43 μB on each atom): forces and stress
/// against fourth-order differences. Measured: 1e-9 Ha/Bohr and below
/// 1e-10 Ha/Bohr³; the state takes 66 cycles.
#[test]
#[ignore = "about 90 s in a debug build (ten 66-cycle runs); run with --ignored"]
fn a_tilted_antiparallel_hydrogen_pair_matches_fourth_order_differences() {
    let (ground, _) = check_force(&ForceCase {
        crystal: &|ctx, shift| hydrogen_pair(ctx, pair_lattice(), shift),
        lattice: pair_lattice(),
        settings: tight(3.0),
        options: tilted_antiparallel(),
        atom: 0,
        direction: [0.6, -0.3, 0.5],
        step: 2e-3,
        fourth_order: true,
    });
    assert!(ground.absolute_magnetisation > 1.0);
    check_stress(
        &|ctx, lattice| hydrogen_pair(ctx, lattice, [0.0; 3]),
        pair_lattice(),
        &tight(3.0),
        &tilted_antiparallel(),
        2e-3,
        true,
    );
}
