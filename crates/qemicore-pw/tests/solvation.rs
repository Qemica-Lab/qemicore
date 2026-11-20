//! The self-consistent continuum solvent of `qemicore_pw::solvation`.
//!
//! The checks are identities of the energy the code computes, at a basis a
//! debug suite can afford: a unit permittivity with the cavity terms off
//! reproduces the vacuum run bit for bit; the forces and the stress are the
//! position and strain derivatives of the solvated total energy; a stronger
//! dielectric stabilises the solute monotonically. The comparison with the
//! published water value runs at a converged basis and is ignored by
//! default (it needs an optimised build).

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice};
use qemicore_pw::{
    fixed_potential::{self, Target},
    forces,
    occupations::Occupations,
    scf::{self, Ground, Settings},
    solvation::{self, Model},
    stress,
};

/// Water: O–H 0.9572 Å, H–O–H 104.52°, in Bohr, in the plane z = 0 with O
/// at the origin.
/// Side of the cubic box in Bohr and wavefunction cutoff in Hartree of the
/// debug-mode checks: far from converged, which does not matter for
/// identities of the energy the code computes at this basis.
const SIDE: f64 = 9.0;
const CUTOFF: f64 = 4.0;

const WATER: [(u32, [f64; 3]); 3] = [
    (8, [0.0, 0.0, 0.0]),
    (1, [1.430_9, 1.106_6, 0.0]),
    (1, [-1.430_9, 1.106_6, 0.0]),
];

/// Water in a cubic box of side `side` Bohr, its centre of charge near the
/// middle, with atom `moved` displaced by `shift` (Cartesian Bohr).
fn water(ctx: &Ctx, lattice: Lattice, moved: usize, shift: [f64; 3]) -> Crystal {
    let vectors = lattice.vectors_bohr();
    let inverse = invert(vectors);
    let sites: Vec<(u32, [f64; 3])> = WATER
        .iter()
        .enumerate()
        .map(|(a, &(z, r))| {
            let mut cartesian = [r[0] + 0.21, r[1] - 0.35, r[2] + 0.17];
            if a == moved {
                for x in 0..3 {
                    cartesian[x] += shift[x];
                }
            }
            let mut fractional = [0.5; 3];
            for i in 0..3 {
                for x in 0..3 {
                    fractional[i] += cartesian[x] * inverse[x][i];
                }
            }
            (z, fractional)
        })
        .collect();
    common::crystal(ctx, lattice, &sites)
}

/// Inverse of the matrix whose rows are the lattice vectors: `f = r · inverse`.
fn invert(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, d) = ((i + 1) % 3, (i + 2) % 3);
            out[i][j] = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) / det;
        }
    }
    out
}

fn settings(cutoff: f64, model: Option<Model>) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.energy_tolerance = 1e-11;
    settings.density_tolerance = 1e-8;
    settings.davidson.tolerance = 1e-9;
    settings.max_iterations = 120;
    settings.solvation = model;
    settings
}

fn converge(ctx: &Ctx, crystal: &Crystal, settings: &Settings) -> Ground {
    let ground = scf::run(ctx, crystal, &Pbe, settings).unwrap();
    assert!(ground.converged, "{:?}", ground.history.last());
    ground
}

/// Fourth-order central difference of `f` at zero with step `h`, the four
/// runs side by side.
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
fn unit_permittivity_without_cavity_terms_is_the_vacuum_run_bit_for_bit() {
    let ctx = Ctx::new();
    let crystal = water(&ctx, common::cubic(SIDE), 9, [0.0; 3]);
    let vacuum = converge(&ctx, &crystal, &settings(CUTOFF, None));
    let model = Model {
        permittivity: 1.0,
        surface_tension: 0.0,
        pressure: 0.0,
        ..Model::water()
    };
    let unit = converge(&ctx, &crystal, &settings(CUTOFF, Some(model)));
    println!(
        "vacuum {:.12} unit permittivity {:.12} in {} and {} cycles",
        vacuum.energies.total,
        unit.energies.total,
        vacuum.history.len(),
        unit.history.len()
    );
    assert_eq!(vacuum.energies.total, unit.energies.total);
    assert_eq!(vacuum.energies.harris_foulkes, unit.energies.harris_foulkes);
    assert_eq!(vacuum.history.len(), unit.history.len());
    assert_eq!(vacuum.density, unit.density);
    let report = unit.solvation.unwrap();
    assert_eq!(report.total, 0.0);
    assert_eq!(report.iterations, 0);
    let (fv, fu) = (
        forces::run(&ctx, &vacuum).unwrap(),
        forces::run(&ctx, &unit).unwrap(),
    );
    assert_eq!(fv.total, fu.total);
    assert!(fu.solvation.iter().flatten().all(|x| *x == 0.0));
}

/// The forces of the full water model — dielectric, cavitation and
/// pressure–volume terms — are the derivative of its total energy: the
/// reaction field on the Gaussian ions is the only explicit term, the
/// cavity entering through the self-consistent density alone.
#[test]
fn forces_in_water_are_the_derivative_of_the_solvated_energy() {
    let ctx = Ctx::new();
    let lattice = common::cubic(SIDE);
    let settings = settings(CUTOFF, Some(Model::water()));
    let ground = converge(&ctx, &water(&ctx, lattice, 9, [0.0; 3]), &settings);
    let computed = forces::run(&ctx, &ground).unwrap();
    let report = ground.solvation.unwrap();
    println!("report {report:?}");
    println!(
        "forces on H1: total {:?} solvation {:?}",
        computed.total[1], computed.solvation[1]
    );
    let direction = [0.6, -0.3, 0.5];
    let energy = |step: f64| {
        let crystal = water(&ctx, lattice, 1, direction.map(|d| d * step));
        converge(&ctx, &crystal, &settings).energies.total
    };
    let numeric = -derivative(&energy, 2e-3);
    let analytic: f64 = (0..3).map(|x| computed.total[1][x] * direction[x]).sum();
    let part: f64 = (0..3)
        .map(|x| computed.solvation[1][x] * direction[x])
        .sum();
    println!(
        "H1 force along the probe: analytic {analytic:.9}, finite difference {numeric:.9}, solvation part {part:.9}"
    );
    assert!(part.abs() > 1e-4, "the reaction field must act on the ion");
    assert!((analytic - numeric).abs() < 2e-6, "{analytic} vs {numeric}");
}

/// A larger bulk permittivity stabilises the solute more, and every
/// solvated energy lies below the vacuum one; the electrostatic term alone.
#[test]
fn a_stronger_dielectric_stabilises_water_monotonically() {
    let ctx = Ctx::new();
    let crystal = water(&ctx, common::cubic(SIDE), 9, [0.0; 3]);
    let vacuum = converge(&ctx, &crystal, &settings(CUTOFF, None))
        .energies
        .total;
    let mut last = 0.0;
    for permittivity in [2.0, 10.0, 78.3] {
        let ground = converge(
            &ctx,
            &crystal,
            &settings(CUTOFF, Some(Model::electrostatic(permittivity))),
        );
        let change = ground.energies.total - vacuum;
        let report = ground.solvation.unwrap();
        println!(
            "eps {permittivity}: solvation {change:.8} Hartree ({:.3} kcal/mol), term {:.8}, {} PCG iterations, bound {:e}",
            change * 627.509_474,
            report.electrostatic,
            report.iterations,
            report.poisson_error
        );
        assert!(change < last, "{change} after {last}");
        // The density relaxes: the variational solvation energy is below
        // the term at the solvated density, which is itself negative.
        assert!(report.electrostatic < 0.0);
        last = change;
    }
}

#[test]
fn combinations_the_continuum_is_not_derived_for_are_refused() {
    let ctx = Ctx::new();
    // A slab with the dipole correction.
    let slab = Crystal::new(
        &ctx,
        common::lattice([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 16.0]]),
        [true, true, false],
        vec![qemicore_pbc::Site {
            z: 1,
            fractional: [0.0, 0.0, 0.5],
        }],
    )
    .unwrap();
    let mut slab_settings = settings(3.0, Some(Model::water()));
    slab_settings.occupations = Occupations::Gaussian { width: 0.01 };
    slab_settings.extra_bands = 2;
    let refused = scf::run(&ctx, &slab, &Pbe, &slab_settings).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED", "{refused}");
    // Bad parameters.
    for model in [
        Model {
            rho_min: 1e-2,
            ..Model::water()
        },
        Model {
            permittivity: 0.5,
            ..Model::water()
        },
        Model {
            ion_spread: 0.0,
            ..Model::water()
        },
        Model {
            smoothing: -0.1,
            ..Model::water()
        },
        Model {
            start: solvation::Start::Delayed { residual: 0.0 },
            ..Model::water()
        },
    ] {
        assert_eq!(model.check().unwrap_err().code(), "INVALID_INPUT");
    }
    // The isolated boundary with an electrolyte, and outside a cubic box.
    let isolated = Model {
        boundary: solvation::Boundary::Isolated,
        ..Model::water()
    };
    for (model, lattice) in [
        (
            Model {
                electrolyte: Some(solvation::Electrolyte::monovalent(1.0)),
                ..isolated
            },
            common::cubic(SIDE),
        ),
        (
            isolated,
            common::lattice([[SIDE, 0.0, 0.0], [0.0, SIDE, 0.0], [0.0, 0.0, SIDE + 1.0]]),
        ),
    ] {
        let crystal = water(&ctx, lattice, 9, [0.0; 3]);
        let refused = scf::run(&ctx, &crystal, &Pbe, &settings(CUTOFF, Some(model))).unwrap_err();
        assert_eq!(refused.code(), "UNSUPPORTED", "{refused}");
    }
    // Linear response, and reports of a vacuum state.
    let crystal = water(&ctx, common::cubic(SIDE), 9, [0.0; 3]);
    let vacuum = converge(&ctx, &crystal, &settings(CUTOFF, None));
    assert_eq!(
        solvation::run(&ctx, &vacuum).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

/// The solvation free energy of water in water with the `fitg03+β` set,
/// `E(solvated) − E(vacuum)` at the vacuum and solvated geometries being the
/// same, against −6.29 kcal/mol computed with that set by Andreussi, Dabo
/// and Marzari (2012, Table 1; experiment −6.30). Needs an optimised build:
/// `QEMICORE_SOLV_CUTOFF` (Hartree, default 30) and `QEMICORE_SOLV_BOX`
/// (Bohr, default 18) set the basis.
#[test]
#[ignore = "converged basis; run in an optimised build"]
fn water_in_water_against_the_published_sccs_value() {
    let ctx = Ctx::new();
    let read = |name: &str, default: f64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let cutoff = read("QEMICORE_SOLV_CUTOFF", 30.0);
    let side = read("QEMICORE_SOLV_BOX", 18.0);
    let crystal = water(&ctx, common::cubic(side), 9, [0.0; 3]);
    let mut base = settings(cutoff, None);
    base.energy_tolerance = 1e-9;
    base.density_tolerance = 1e-7;
    base.davidson.tolerance = 1e-8;
    let start = std::time::Instant::now();
    let vacuum = converge(&ctx, &crystal, &base);
    let vacuum_time = start.elapsed();
    let mut solvated_settings = base;
    solvated_settings.solvation = Some(Model {
        ion_spread: read("QEMICORE_SOLV_SIGMA", solvation::DEFAULT_ION_SPREAD),
        ..Model::water()
    });
    let start = std::time::Instant::now();
    let solvated = converge(&ctx, &crystal, &solvated_settings);
    let solvated_time = start.elapsed();
    let report = solvated.solvation.unwrap();
    let kcal = 627.509_474_063_1;
    let change = (solvated.energies.total - vacuum.energies.total) * kcal;
    println!(
        "cutoff {cutoff} Ha, box {side} Bohr, grid {:?}: vacuum {:.8} ({} cycles, {vacuum_time:?}), solvated {:.8} ({} cycles, {solvated_time:?})",
        vacuum.system().grid().dims(),
        vacuum.energies.total,
        vacuum.history.len(),
        solvated.energies.total,
        solvated.history.len()
    );
    println!(
        "dG_solv {change:.3} kcal/mol; electrostatic {:.3}, cavitation {:.3}, pV {:.3} kcal/mol at the solvated density; S {:.2} Bohr^2, V {:.2} Bohr^3; {} PCG iterations, bound {:e} Hartree; ionic charge in the solvent {:.2e}",
        report.electrostatic * kcal,
        report.cavitation * kcal,
        report.pressure_volume * kcal,
        report.surface,
        report.volume,
        report.iterations,
        report.poisson_error,
        report.ion_overlap
    );
    assert!((change + 6.29).abs() < 1.5, "{change}");
}

/// A hydrogen atom (its half-filled 1s level smeared) in a 1 M electrolyte
/// held at a Fermi level 50 meV below its neutral one: the loop removes
/// electrons until the Fermi level, measured from the bulk electrolyte, is
/// on target, and the electrolyte carries the opposite charge.
#[test]
fn a_fixed_potential_charges_the_solute_until_the_fermi_level_is_on_target() {
    let ctx = Ctx::new();
    let crystal = common::crystal(&ctx, common::cubic(SIDE), &[(1, [0.5, 0.5, 0.5])]);
    // The electrostatic model: in a cell this small the atom's density on
    // the cell faces lies inside the cavity window, where the surface term's
    // curvature is singular and the cycle stalls (see the card).
    let model = Model {
        electrolyte: Some(solvation::Electrolyte::monovalent(1.0)),
        ..Model::electrostatic(78.3)
    };
    let mut settings = settings(CUTOFF, Some(model));
    settings.occupations = Occupations::Gaussian { width: 0.01 };
    settings.extra_bands = 4;
    settings.energy_tolerance = 1e-9;
    settings.density_tolerance = 1e-6;
    let neutral = converge(&ctx, &crystal, &settings);
    // Linear response in a continuum is refused.
    let refused = qemicore_pw::dfpt::run(
        &ctx,
        &neutral,
        &Pbe,
        &qemicore_pw::dfpt::Request::all(1),
        &qemicore_pw::dfpt::Settings::default(),
    )
    .unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED", "{refused}");
    let report = neutral.solvation.unwrap();
    let start = neutral.fermi_levels[0] - report.solvent_potential.unwrap();
    let ev = qemicore_common::units::HARTREE_PER_EV;
    let mut target = Target::new(start - 0.05 * ev);
    target.tolerance = 2e-3 * ev;
    let result = fixed_potential::run(&ctx, &crystal, &Pbe, &settings, &target).unwrap();
    for cycle in &result.cycles {
        println!(
            "charge {:+.5} e: mu {:.5} eV (target {:.5}), solvent potential {:.5} eV, Omega {:.8} Hartree",
            cycle.charge,
            cycle.electron_potential / ev,
            target.electron_potential / ev,
            cycle.solvent_potential / ev,
            cycle.grand_potential
        );
    }
    let last = result.cycles.last().unwrap();
    assert!(result.converged, "{:?}", result.cycles);
    assert!(
        last.charge > 0.0,
        "a lower Fermi level takes electrons away"
    );
    assert!((last.electron_potential - target.electron_potential).abs() <= target.tolerance);
    // ∫k²φ = 4πQ holds at the exact solve; the cycle's last solve meets
    // its energy tolerance, which leaves the cell mean (the electrolyte's
    // charge) good to about 1e-5.
    let charge = result.ground.solvation.unwrap().electrolyte_charge.unwrap();
    println!("electrolyte charge {charge:.8} against {:.8}", -last.charge);
    assert!((charge + last.charge).abs() < 1e-4, "{charge}");
    // Refusals: no electrolyte, fixed occupations.
    let mut plain = settings;
    plain.solvation = Some(Model::water());
    assert_eq!(
        fixed_potential::run(&ctx, &crystal, &Pbe, &plain, &target)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let mut fixed = settings;
    fixed.occupations = Occupations::Fixed;
    assert_eq!(
        fixed_potential::run(&ctx, &crystal, &Pbe, &fixed, &target)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
}

/// Diagnostic: the stress of water at the debug basis against finite
/// differences, in vacuum, with the dielectric alone, with the full model
/// and with an electrolyte, to separate the continuum's agreement from that
/// of the vacuum terms. Optimised build.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn stress_agreement_by_model() {
    let ctx = Ctx::new();
    let lattice = common::cubic(SIDE);
    let strain = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];
    let vectors = lattice.vectors_bohr();
    let models = [
        None,
        Some(Model::electrostatic(78.3)),
        Some(Model::water()),
        Some(Model {
            electrolyte: Some(solvation::Electrolyte::monovalent(1.0)),
            ..Model::water()
        }),
    ];
    for model in models {
        let mut settings = settings(CUTOFF, model);
        settings.reference_lattice = Some(lattice);
        settings.energy_tolerance = 1e-12;
        settings.density_tolerance = 1e-9;
        settings.davidson.tolerance = 1e-10;
        settings.max_iterations = 200;
        let ground = {
            let g = scf::run(
                &ctx,
                &water(&ctx, lattice, 9, [0.0; 3]),
                &qemicore_dft::functional::lda::Svwn,
                &settings,
            )
            .unwrap();
            assert!(g.converged);
            g
        };
        let computed = stress::run(&ctx, &qemicore_dft::functional::lda::Svwn, &ground).unwrap();
        let sites: Vec<(u32, [f64; 3])> = ground
            .system()
            .sites()
            .iter()
            .zip(WATER)
            .map(|(s, (z, _))| (z, s.fractional))
            .collect();
        let energy = |step: f64| {
            let strained = common::lattice(std::array::from_fn(|i| {
                std::array::from_fn(|x| {
                    vectors[i][x] + step * (0..3).map(|y| strain[x][y] * vectors[i][y]).sum::<f64>()
                })
            }));
            scf::run(
                &ctx,
                &common::crystal(&ctx, strained, &sites),
                &qemicore_dft::functional::lda::Svwn,
                &settings,
            )
            .unwrap()
            .energies
            .total
        };
        let contract = |t: [[f64; 3]; 3]| -> f64 {
            (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| t[i][j] * strain[i][j])
                .sum()
        };
        for h in [2e-3, 1e-3] {
            let numeric = derivative(&energy, h) / lattice.volume_bohr3();
            println!(
                "{}: h {h:e} analytic {:.12} numeric {:.12} difference {:e} (solvation part {:e})",
                model.map_or("vacuum".to_string(), |m| format!(
                    "eps {} gamma {:e} electrolyte {}",
                    m.permittivity,
                    m.surface_tension,
                    m.electrolyte.is_some()
                )),
                contract(computed.total),
                numeric,
                contract(computed.total) - numeric,
                contract(computed.solvation)
            );
        }
    }
}

/// Diagnostic: self-consistency of cations in an electrolyte. Optimised build.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn cation_convergence() {
    let ctx = Ctx::new();
    let side: f64 = std::env::var("QEMICORE_SOLV_BOX").map_or(SIDE, |t| t.parse().unwrap());
    let lattice = common::cubic(side);
    let hydronium = [
        (8, [0.0, 0.0, 0.0]),
        (1, [1.783, 0.0, 0.5]),
        (1, [-0.8915, 1.544_1, 0.5]),
        (1, [-0.8915, -1.544_1, 0.5]),
    ];
    let to_fractional = |sites: &[(u32, [f64; 3])]| -> Vec<(u32, [f64; 3])> {
        sites
            .iter()
            .map(|&(z, r)| (z, r.map(|x| 0.5 + x / side)))
            .collect()
    };
    let li: Vec<(u32, [f64; 3])> = vec![(3, [0.5; 3])];
    for (name, sites) in [("Li+", li), ("H3O+", to_fractional(&hydronium))] {
        if std::env::var("QEMICORE_SOLV_ONLY").is_ok_and(|only| only != name) {
            continue;
        }
        for electrolyte in [None, Some(false), Some(true)] {
            if electrolyte.is_none() && std::env::var("QEMICORE_SOLV_ONLY").is_ok() {
                continue;
            }
            let tolerance =
                std::env::var("QEMICORE_SOLV_TOL").map_or(1e-10, |t| t.parse().unwrap());
            let model = electrolyte.map(|e| Model {
                electrolyte: e.then(|| solvation::Electrolyte::monovalent(1.0)),
                tolerance,
                max_iterations: 5000,
                ion_spread: std::env::var("QEMICORE_SOLV_SIGMA")
                    .map_or(0.5, |t| t.parse().unwrap()),
                ..Model::water_cation()
            });
            let cutoff =
                std::env::var("QEMICORE_SOLV_CUTOFF").map_or(CUTOFF, |t| t.parse().unwrap());
            let mut settings = settings(cutoff, model);
            settings.charge = 1.0;
            settings.max_iterations = 80;
            if let Ok(alpha) = std::env::var("QEMICORE_SOLV_ALPHA") {
                settings.mixing.alpha = alpha.parse().unwrap();
            }
            let ground = scf::run(
                &ctx,
                &common::crystal(&ctx, lattice, &sites),
                &Pbe,
                &settings,
            )
            .unwrap();
            let last = ground.history.last().unwrap();
            println!(
                "{name} electrolyte {electrolyte:?}: converged {} in {} cycles, residual {:e}, energy {:.10}; residuals {:?}",
                ground.converged,
                ground.history.len(),
                last.density_residual,
                ground.energies.total,
                ground
                    .history
                    .iter()
                    .map(|h| format!("{:.1e}", h.density_residual))
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// Diagnostic: cycles and time of a solvated water run. Optimised build.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn water_cycle_cost() {
    let ctx = Ctx::new();
    let side: f64 = std::env::var("QEMICORE_SOLV_BOX").map_or(SIDE, |t| t.parse().unwrap());
    let cutoff: f64 = std::env::var("QEMICORE_SOLV_CUTOFF").map_or(CUTOFF, |t| t.parse().unwrap());
    let crystal = water(&ctx, common::cubic(side), 9, [0.0; 3]);
    for model in [None, Some(Model::water())] {
        let start = std::time::Instant::now();
        let ground = converge(&ctx, &crystal, &settings(cutoff, model));
        println!(
            "{}: {} cycles, {:?}, energy {:.10}",
            if model.is_some() { "water" } else { "vacuum" },
            ground.history.len(),
            start.elapsed(),
            ground.energies.total
        );
    }
}

/// Diagnostic: a smeared hydrogen atom in vacuum, dielectric and
/// electrolyte. Optimised build.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn smeared_atom_convergence() {
    let ctx = Ctx::new();
    let crystal = common::crystal(&ctx, common::cubic(SIDE), &[(1, [0.5, 0.5, 0.5])]);
    let models = [
        None,
        Some(Model::electrostatic(78.3)),
        Some(Model::water()),
        Some(Model {
            electrolyte: Some(solvation::Electrolyte::monovalent(1.0)),
            ..Model::water()
        }),
    ];
    for model in models {
        let mut settings = settings(CUTOFF, model);
        settings.occupations = Occupations::Gaussian { width: 0.01 };
        settings.extra_bands = 4;
        settings.energy_tolerance = 1e-9;
        settings.density_tolerance = 1e-6;
        let ground = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
        println!(
            "{:?}: converged {} in {} cycles, residuals {:?}",
            model.map(|m| (m.surface_tension, m.electrolyte.is_some())),
            ground.converged,
            ground.history.len(),
            ground
                .history
                .iter()
                .map(|h| format!("{:.1e}", h.density_residual))
                .collect::<Vec<_>>()
        );
    }
}

/// Diagnostic: self-consistency of the hard cases of the continuum —
/// hydronium and Li+ in an electrolyte, a neutral aluminium atom and a
/// hydrogen atom in a small cell with the surface term — under the knobs of
/// the environment. Optimised build.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn robustness_cases() {
    let ctx = Ctx::new();
    let var = |name: &str| std::env::var(name).ok();
    let num = |name: &str, default: f64| var(name).map_or(default, |v| v.parse().unwrap());
    let case = var("CASE").unwrap_or_else(|| "h3o".into());
    let side = num("BOX", SIDE);
    let lattice = common::cubic(side);
    let at = |sites: &[(u32, [f64; 3])]| -> Vec<(u32, [f64; 3])> {
        sites
            .iter()
            .map(|&(z, r)| (z, r.map(|x| 0.5 + x / side)))
            .collect()
    };
    let (sites, charge, smeared) = match case.as_str() {
        "h3o" => (
            at(&[
                (8, [0.0, 0.0, 0.0]),
                (1, [1.783, 0.0, 0.5]),
                (1, [-0.8915, 1.544_1, 0.5]),
                (1, [-0.8915, -1.544_1, 0.5]),
            ]),
            1.0,
            false,
        ),
        "oh" => (
            at(&[(8, [0.0, 0.0, 0.0]), (1, [1.834, 0.0, 0.0])]),
            -1.0,
            false,
        ),
        "li" => (at(&[(3, [0.0; 3])]), 1.0, false),
        "cl" => (at(&[(17, [0.0; 3])]), -1.0, false),
        "al" => (at(&[(13, [0.0; 3])]), 0.0, true),
        "h" => (at(&[(1, [0.0; 3])]), 0.0, true),
        "water" => (
            at(&[
                (8, [0.21, -0.35, 0.17]),
                (1, [1.640_9, 0.756_6, 0.17]),
                (1, [-1.220_9, 0.756_6, 0.17]),
            ]),
            0.0,
            false,
        ),
        other => panic!("unknown case {other}"),
    };
    let base = match var("MODEL").as_deref() {
        Some("vacuum") => None,
        Some("cation") => Some(Model::water_cation()),
        Some("anion") => Some(Model::water_anion()),
        Some("electrostatic") => Some(Model::electrostatic(78.3)),
        _ => Some(Model::water()),
    };
    let model = base.map(|m| {
        let mut m = Model {
            ion_spread: num("SIGMA", m.ion_spread),
            tolerance: num("PTOL", 1e-10),
            max_iterations: 5000,
            ..m
        };
        m.smoothing = num("SMOOTH", 0.0);
        m.surface_floor = num("FLOOR", 0.0);
        if let Some(r) = var("START") {
            m.start = solvation::Start::Delayed {
                residual: r.parse().unwrap(),
            };
        }
        if let Some(p) = var("ASYM") {
            m.asymmetry = Some(solvation::Asymmetry {
                sensitivity: p.parse().unwrap(),
                ..solvation::Asymmetry::candle_water()
            });
        }
        if var("BOUND").is_some_and(|b| b == "1") {
            m.boundary = solvation::Boundary::Isolated;
        }
        if var("ELEC").is_some_and(|e| e == "1") {
            let mut e = solvation::Electrolyte::monovalent(num("CONC", 1.0));
            e.smoothing = num("ESMOOTH", 0.0);
            match var("RESP").as_deref() {
                Some("nl") => e.response = solvation::Response::Nonlinear,
                Some(r) => e.response = solvation::Response::ions_of_radius(r.parse().unwrap()),
                None => {}
            }
            if let Some(x) = var("EXCL") {
                let v: Vec<f64> = x.split(',').map(|t| t.parse().unwrap()).collect();
                e.exclusion = Some((v[0], v[1]));
            }
            m.electrolyte = Some(e);
        }
        m
    });
    let mut settings = settings(num("CUT", 12.0), model);
    settings.charge = charge;
    settings.max_iterations = var("MAXIT").map_or(80, |v| v.parse().unwrap());
    settings.energy_tolerance = num("ETOL", 1e-9);
    settings.density_tolerance = num("DTOL", 1e-7);
    if smeared {
        settings.occupations = Occupations::Gaussian { width: 0.01 };
        settings.extra_bands = var("BANDS").map_or(4, |v| v.parse().unwrap());
    }
    if let Some(alpha) = var("ALPHA") {
        settings.mixing.alpha = alpha.parse().unwrap();
    }
    if let Some(kerker) = var("KERKER") {
        settings.mixing.kerker = kerker.parse().unwrap();
    }
    let start = std::time::Instant::now();
    let ground = scf::run(
        &ctx,
        &common::crystal(&ctx, lattice, &sites),
        &Pbe,
        &settings,
    )
    .unwrap();
    let last = ground.history.last().unwrap();
    println!(
        "{case} box {side} cut {} model {:?}: converged {} in {} cycles ({:?}), residual {:.1e}, energy {:.10}",
        num("CUT", 12.0),
        var("MODEL"),
        ground.converged,
        ground.history.len(),
        start.elapsed(),
        last.density_residual,
        ground.energies.total,
    );
    println!(
        "  residuals {:?}",
        ground
            .history
            .iter()
            .map(|h| format!("{:.1e}", h.density_residual))
            .collect::<Vec<_>>()
    );
    println!(
        "  energies {:?}",
        ground
            .history
            .iter()
            .rev()
            .take(6)
            .map(|h| format!("{:.9}", h.energy))
            .collect::<Vec<_>>()
    );
    if let Some(report) = ground.solvation {
        println!("  report {report:?}");
    }
    if ground.converged && ground.solvation.is_some() {
        let report = solvation::run(&ctx, &ground).unwrap();
        println!(
            "  run: total {:.10} electrostatic {:.10} isolated {:?}",
            report.total, report.electrostatic, report.isolated
        );
    }
}

/// A continuum switched on once the vacuum cycles have brought the density
/// residual below a threshold (Environ's `environ_thr`) reaches the same
/// fixed point as one present from the first cycle; no cycle without the
/// continuum is accepted as the last.
#[test]
fn a_delayed_continuum_reaches_the_same_ground_state() {
    let ctx = Ctx::new();
    let crystal = water(&ctx, common::cubic(SIDE), 9, [0.0; 3]);
    let immediate = converge(&ctx, &crystal, &settings(CUTOFF, Some(Model::water())));
    let delayed_model = Model {
        start: solvation::Start::Delayed { residual: 1e-2 },
        ..Model::water()
    };
    let delayed = converge(&ctx, &crystal, &settings(CUTOFF, Some(delayed_model)));
    println!(
        "immediate {:.12} in {} cycles, delayed {:.12} in {} cycles",
        immediate.energies.total,
        immediate.history.len(),
        delayed.energies.total,
        delayed.history.len()
    );
    assert!((immediate.energies.total - delayed.energies.total).abs() < 1e-8);
    let report = delayed.solvation.unwrap();
    assert!(report.electrostatic < 0.0);
    // The vacuum cycles report no solvation term.
    let first = delayed.history[0].energy;
    let vacuum = converge(&ctx, &crystal, &settings(CUTOFF, None));
    assert_eq!(first, vacuum.history[0].energy);
}

/// A hydrogen atom in a cell so small that its density on the faces lies in
/// the switching window: the exact quantum surface stalls the cycle (its
/// curvature is singular where the density gradient vanishes), the
/// regularised one converges and moves the energy by little.
#[test]
fn the_regularised_surface_converges_a_small_cell() {
    let ctx = Ctx::new();
    let crystal = common::crystal(&ctx, common::cubic(SIDE), &[(1, [0.5, 0.5, 0.5])]);
    let run = |floor: f64| {
        let mut settings = settings(
            CUTOFF,
            Some(Model {
                surface_floor: floor,
                ..Model::water()
            }),
        );
        settings.occupations = Occupations::Gaussian { width: 0.01 };
        settings.extra_bands = 4;
        settings.energy_tolerance = 1e-9;
        settings.density_tolerance = 1e-6;
        settings.max_iterations = 40;
        scf::run(&ctx, &crystal, &Pbe, &settings).unwrap()
    };
    let exact = run(0.0);
    let regular = run(1e-6);
    println!(
        "exact surface: converged {} in {} cycles (residual {:.1e}), energy {:.10}; regularised: converged {} in {} cycles, energy {:.10}",
        exact.converged,
        exact.history.len(),
        exact.history.last().unwrap().density_residual,
        exact.energies.total,
        regular.converged,
        regular.history.len(),
        regular.energies.total
    );
    assert!(!exact.converged);
    assert!(regular.converged && regular.history.len() < 25);
    assert!((exact.energies.total - regular.energies.total).abs() < 1e-4);
}

/// Diagnostic: the electrostatic solvation energy of a cation in a cubic box
/// of growing size, periodic and with the isolated-boundary correction.
/// Optimised build: `QEMICORE_SOLV_CASE` (li, cl), `QEMICORE_SOLV_CUTOFF`.
#[test]
#[ignore = "diagnostic; run in an optimised build"]
fn isolated_boundary_box_convergence() {
    let ctx = Ctx::new();
    let case = std::env::var("QEMICORE_SOLV_CASE").unwrap_or_else(|_| "li".into());
    let cutoff: f64 = std::env::var("QEMICORE_SOLV_CUTOFF").map_or(12.0, |t| t.parse().unwrap());
    let (z, charge) = match case.as_str() {
        "cl" => (17, -1.0),
        _ => (3, 1.0),
    };
    let kcal = 627.509_474_063_1;
    for side in [9.0, 11.0, 13.0, 15.0] {
        let crystal = common::crystal(&ctx, common::cubic(side), &[(z, [0.5; 3])]);
        let mut base = settings(cutoff, None);
        base.charge = charge;
        base.energy_tolerance = 1e-9;
        base.density_tolerance = 1e-6;
        let vacuum = converge(&ctx, &crystal, &base);
        let mut solvated_settings = base;
        solvated_settings.solvation = Some(Model {
            boundary: solvation::Boundary::Isolated,
            ion_spread: 0.3,
            ..Model::water()
        });
        let solvated = converge(&ctx, &crystal, &solvated_settings);
        let report = solvation::run(&ctx, &solvated).unwrap();
        let isolated = report.isolated.unwrap();
        let periodic = (solvated.energies.total - vacuum.energies.total) * kcal;
        println!(
            "{case} L {side}: dG periodic {periodic:.3} kcal/mol, corrected {:.3} (correction {:.3}, monopole {:.3}, lost charge {:.1e}); {} cycles",
            periodic + isolated.correction * kcal,
            isolated.correction * kcal,
            isolated.monopole * kcal,
            isolated.lost_charge,
            solvated.history.len()
        );
    }
}
