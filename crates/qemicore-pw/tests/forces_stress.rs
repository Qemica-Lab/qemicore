//! Analytic forces and stress against central finite differences of the
//! total (or free) energy, and their symmetry properties.
//!
//! Cutoffs are far below the pseudopotentials' hints so the tests stay fast in
//! debug. That does not weaken them: the forces and the stress are derivatives
//! of the energy the code computes at *this* basis, and the comparison is with
//! finite differences of that same energy.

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
use qemicore_dft::functional::{Functional, lda::Svwn, pbe::Pbe};
use qemicore_pbc::{Crystal, Lattice, kpoints::Centering};
use qemicore_pw::{
    forces,
    occupations::Occupations,
    scf::{self, Ground, Settings},
    stress,
};

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings
}

fn converge(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
) -> Ground {
    let ground = scf::run(ctx, crystal, functional, settings).unwrap();
    assert!(ground.converged, "history {:?}", ground.history.last());
    ground
}

/// Fourth-order central difference of `f` at zero with step `h`. The four
/// evaluations are independent self-consistent runs and are made side by side.
fn derivative(f: &(dyn Fn(f64) -> f64 + Sync), h: f64) -> f64 {
    let mut values = [0.0; 4];
    std::thread::scope(|scope| {
        for (value, factor) in values.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            scope.spawn(move || *value = f(factor * h));
        }
    });
    (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
}

fn displaced_silicon(ctx: &Ctx, shift: [f64; 3]) -> Crystal {
    let first = [0.01, -0.02, 0.015];
    common::crystal(
        ctx,
        common::fcc(10.26),
        &[
            (14, std::array::from_fn(|a| first[a] + shift[a])),
            (14, [0.26, 0.235, 0.255]),
        ],
    )
}

#[test]
fn forces_match_finite_differences_of_the_energy_for_displaced_silicon() {
    let ctx = Ctx::new();
    let settings = tight(4.0, [2, 2, 2]);
    let ground = converge(&ctx, &displaced_silicon(&ctx, [0.0; 3]), &Pbe, &settings);
    let computed = forces::run(&ctx, &ground).unwrap();
    // Move atom 0 along a generic fractional direction; the Cartesian
    // displacement per unit step is Σ_i d_i a_i.
    let direction = [0.6, -0.3, 0.5];
    let lattice = common::fcc(10.26).vectors_bohr();
    let cartesian: [f64; 3] =
        std::array::from_fn(|x| (0..3).map(|i| direction[i] * lattice[i][x]).sum::<f64>());
    let energy = |step: f64| {
        let crystal = displaced_silicon(&ctx, direction.map(|d| d * step));
        converge(&ctx, &crystal, &Pbe, &settings).energies.total
    };
    let numeric = -derivative(&energy, 2e-3);
    let analytic: f64 = (0..3).map(|x| computed.total[0][x] * cartesian[x]).sum();
    println!(
        "Si force along the probe direction: analytic {analytic:.9}, finite difference {numeric:.9}"
    );
    println!(
        "  parts: local {:?} nonlocal {:?} core {:?} ewald {:?}",
        computed.local[0], computed.nonlocal[0], computed.core[0], computed.ewald[0]
    );
    println!("  net force {:?}", computed.net);
    assert!(analytic.abs() > 1e-3, "the probe must see a real force");
    assert!((analytic - numeric).abs() < 2e-6, "{analytic} vs {numeric}");
    // Every part is present for this pseudopotential.
    for part in [
        &computed.local,
        &computed.nonlocal,
        &computed.core,
        &computed.ewald,
    ] {
        assert!(part[0].iter().any(|x| x.abs() > 1e-4));
    }
    // The net force is the grid's breaking of translation invariance only.
    assert!(
        computed.net.iter().all(|x| x.abs() < 2e-3),
        "{:?}",
        computed.net
    );
}

#[test]
fn forces_vanish_by_symmetry_at_the_ideal_diamond_positions() {
    let ctx = Ctx::new();
    let mut centred = tight(4.0, [2, 2, 2]);
    centred.kmesh.centering = Centering::Gamma;
    let ground = converge(&ctx, &common::diamond(&ctx, 14, 10.26), &Pbe, &centred);
    let computed = forces::run(&ctx, &ground).unwrap();
    for force in &computed.total {
        assert!(force.iter().all(|x| x.abs() < 1e-6), "{force:?}");
    }
    assert!(computed.ewald.iter().flatten().all(|x| x.abs() < 1e-9));
    // A shifted 2×2×2 mesh lacks the cubic symmetry of the fcc reciprocal
    // lattice (it holds ±(¼,¼,¼) but not the other three ⟨111⟩ pairs), and
    // without symmetrisation the crystal then feels a force along the bond.
    let ground = converge(
        &ctx,
        &common::diamond(&ctx, 14, 10.26),
        &Pbe,
        &tight(4.0, [2, 2, 2]),
    );
    let broken = forces::run(&ctx, &ground).unwrap();
    println!(
        "shifted-mesh force on the first atom: {:?}",
        broken.total[0]
    );
    assert!(broken.total[0].iter().all(|x| x.abs() > 1e-5));
}

fn strained(lattice: Lattice, strain: [[f64; 3]; 3], step: f64) -> Lattice {
    let vectors = lattice.vectors_bohr();
    common::lattice(std::array::from_fn(|i| {
        std::array::from_fn(|x| {
            vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
        })
    }))
}

fn contract(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| a[i][j] * b[i][j])
        .sum()
}

/// `dE/dh = Ω σ:S` for the strain `ε = h S`, at a fixed set of plane waves.
/// A symmetric strain with a trace, a shear in every plane and unequal axes.
const GENERIC: [[f64; 3]; 3] = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];

fn check_stress(
    functional: &dyn Functional,
    sites: &[(u32, [f64; 3])],
    lattice: Lattice,
    settings: &Settings,
    use_free_energy: bool,
    strains: &[[[f64; 3]; 3]],
) {
    let ctx = Ctx::new();
    let mut settings = *settings;
    settings.reference_lattice = Some(lattice);
    let ground = converge(
        &ctx,
        &common::crystal(&ctx, lattice, sites),
        functional,
        &settings,
    );
    let computed = stress::run(&ctx, functional, &ground).unwrap();
    for a in 0..3 {
        for b in 0..a {
            assert!(
                (computed.total[a][b] - computed.total[b][a]).abs() < 1e-9,
                "stress must be symmetric: {:?}",
                computed.total
            );
        }
    }
    let volume = lattice.volume_bohr3();
    for &strain in strains {
        let energy = |step: f64| {
            let crystal = common::crystal(&ctx, strained(lattice, strain, step), sites);
            let ground = converge(&ctx, &crystal, functional, &settings);
            if use_free_energy {
                ground.energies.free
            } else {
                ground.energies.total
            }
        };
        let numeric = derivative(&energy, 2e-3) / volume;
        let analytic = contract(computed.total, strain);
        println!("stress : strain  analytic {analytic:.10}  finite difference {numeric:.10}");
        assert!((analytic - numeric).abs() < 2e-7, "{analytic} vs {numeric}");
    }
    println!(
        "  kinetic {:?}\n  hartree {:?}\n  xc {:?}\n  local {:?}\n  nonlocal {:?}\n  ewald {:?}",
        computed.kinetic,
        computed.hartree,
        computed.xc,
        computed.local,
        computed.nonlocal,
        computed.ewald
    );
    assert!(
        (computed.pressure
            + (computed.total[0][0] + computed.total[1][1] + computed.total[2][2]) / 3.0)
            .abs()
            < 1e-15
    );
}

#[test]
fn stress_matches_finite_differences_at_fixed_plane_waves_for_gga_silicon_with_core_correction() {
    check_stress(
        &Pbe,
        &[(14, [0.01, -0.02, 0.015]), (14, [0.26, 0.235, 0.255])],
        common::fcc(10.26),
        &tight(4.0, [2, 2, 2]),
        false,
        &[GENERIC],
    );
}

#[test]
fn stress_of_a_smeared_metal_is_the_derivative_of_the_free_energy() {
    let mut settings = tight(4.0, [2, 2, 2]);
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    settings.extra_bands = 4;
    check_stress(
        &Svwn,
        &[(13, [0.0; 3])],
        common::fcc(7.6),
        &settings,
        true,
        &[GENERIC],
    );
}

#[test]
fn unconverged_states_are_refused() {
    let ctx = Ctx::new();
    let mut settings = tight(4.0, [1, 1, 1]);
    settings.max_iterations = 2;
    let ground = scf::run(&ctx, &common::diamond(&ctx, 14, 10.26), &Pbe, &settings).unwrap();
    assert!(!ground.converged && ground.history.len() == 2);
    assert!(forces::run(&ctx, &ground).is_err());
    assert!(stress::run(&ctx, &Pbe, &ground).is_err());
}
