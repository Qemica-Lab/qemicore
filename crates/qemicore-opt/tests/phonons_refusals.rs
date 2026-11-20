//! What the phonon driver asks of its engine, and what it refuses.
//!
//! The contract with the engine — how many calls, in what order, at what
//! geometry — is asserted against the request itself; refusals are asserted
//! to come before any engine call where that is the promise; and the top
//! level is run once end to end to check that every result says what it does
//! not contain.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use std::cell::{Cell, RefCell};

use phonons_support::{Springs, row_times};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings, workspace_bytes};
use qemicore_opt::phonons::supercell::{MAX_SUPERCELL_ATOMS, Supercell};
use qemicore_opt::phonons::{
    self, OMITTED, Path, Request, Sample, Vertex, dispersion, dos, dynamical, mesh, thermo,
};

const SPACING: f64 = 4.0;
const MASS: f64 = 28.0;
const SPRING: f64 = 0.12;

fn chain() -> Springs {
    Springs::chain(SPACING, MASS, &[SPRING])
}

fn zero_forces(request: &Request<'_>) -> Sample {
    Sample {
        energy: 0.0,
        forces: vec![[0.0; 3]; request.fractional.len()],
    }
}

/// The engine is called `6 N_prim` times: each primitive-cell atom, each
/// axis, forward then backward; the displaced atom is the one named, moved by
/// the named amount along the named Cartesian axis, and every other atom is
/// where the supercell has it, bit for bit.
#[test]
fn the_engine_is_asked_for_the_home_cell_displacements_in_order() {
    let model = Springs::diatomic(SPACING, [12.0, 30.0], SPRING);
    let settings = Settings {
        step: 7e-3,
        ..Settings::diagonal([3, 1, 1])
    };
    let supercell = Supercell::diagonal(&model.crystal, [3, 1, 1]).expect("supercell");
    let seen = RefCell::new(Vec::new());
    let constants = force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &settings,
        |_, request: &Request<'_>| {
            assert_eq!(request.lattice, supercell.lattice);
            assert_eq!(request.fractional.len(), 6);
            for (atom, (found, reference)) in request
                .fractional
                .iter()
                .zip(&supercell.fractional)
                .enumerate()
            {
                let moved = row_times(*found, &request.lattice);
                let rest = row_times(*reference, &request.lattice);
                for axis in 0..3 {
                    let expected = if atom == request.atom && axis == request.axis {
                        request.displacement
                    } else {
                        0.0
                    };
                    assert!((moved[axis] - rest[axis] - expected).abs() < 1e-13);
                }
                if atom != request.atom {
                    assert_eq!(found, reference);
                }
            }
            seen.borrow_mut()
                .push((request.atom, request.axis, request.displacement));
            Ok(model.evaluate([3, 1, 1], request))
        },
    )
    .expect("force constants");
    let expected: Vec<(usize, usize, f64)> = (0..2)
        .flat_map(|atom| (0..3).flat_map(move |axis| [(atom, axis, 7e-3), (atom, axis, -7e-3)]))
        .collect();
    assert_eq!(*seen.borrow(), expected);
    assert_eq!(constants.evaluations, 12);
    assert_eq!(constants.step, 7e-3);
    assert_eq!(constants.masses, vec![12.0, 30.0]);
}

/// Inputs that cannot be used are refused before the engine is called.
#[test]
fn unusable_inputs_are_refused_before_any_evaluation() {
    let model = chain();
    let calls = Cell::new(0_usize);
    let attempt = |crystal: &Crystal, masses: &[f64], settings: &Settings| {
        force_constants::compute(&Ctx::new(), crystal, masses, settings, |_, request| {
            calls.set(calls.get() + 1);
            Ok(zero_forces(request))
        })
        .expect_err("refused")
    };
    let good = Settings::diagonal([2, 1, 1]);

    // The supercell: singular, left-handed, an entry too large, too many atoms.
    for matrix in [
        [[2, 0, 0], [0, 1, 0], [2, 1, 0]],
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[65, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[64, 0, 0], [0, 17, 0], [0, 0, 1]],
    ] {
        let error = attempt(&model.crystal, &model.masses, &Settings::new(matrix));
        assert_eq!(error.code(), "INVALID_INPUT", "{matrix:?}");
        assert!(error.to_string().contains("phonons.supercell"), "{error}");
    }
    // The masses.
    for masses in [
        vec![],
        vec![MASS, MASS],
        vec![0.0],
        vec![-1.0],
        vec![f64::NAN],
    ] {
        let error = attempt(&model.crystal, &masses, &good);
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("phonons.masses"), "{error}");
    }
    // The step, by the molecular Hessian's own stencil validation.
    for step in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
        let error = attempt(
            &model.crystal,
            &model.masses,
            &Settings {
                step,
                ..good.clone()
            },
        );
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("hessian.step"), "{error}");
    }
    // The crystal: no atoms, a singular lattice, two atoms at one site.
    let mut empty = model.crystal.clone();
    empty.fractional.clear();
    empty.species.clear();
    let mut flat = model.crystal.clone();
    flat.lattice[2] = [1.0, 0.0, 0.0];
    let double = Crystal {
        fractional: vec![[0.25, 0.5, 0.5], [1.25, 0.5, 0.5]],
        species: vec![0, 0],
        ..model.crystal.clone()
    };
    for crystal in [&empty, &flat] {
        assert_eq!(
            attempt(crystal, &model.masses, &good).code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        attempt(&double, &[MASS, MASS], &good).code(),
        "INVALID_INPUT"
    );
    assert_eq!(calls.get(), 0);
}

/// The ceiling on the supercell is exactly [`MAX_SUPERCELL_ATOMS`].
#[test]
fn the_supercell_ceiling_is_enforced_at_its_stated_value() {
    let crystal = chain().crystal;
    assert_eq!(MAX_SUPERCELL_ATOMS, 1024);
    let largest = Supercell::diagonal(&crystal, [16, 8, 8]).expect("1024 atoms");
    assert_eq!(largest.atoms(), MAX_SUPERCELL_ATOMS);
    let error = Supercell::diagonal(&crystal, [41, 5, 5]).expect_err("1025 atoms");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("1025"), "{error}");
}

/// What an engine can do wrong: fail, return the wrong number of forces, or
/// return something that is not a number.
#[test]
fn a_misbehaving_engine_is_reported() {
    let model = chain();
    let settings = Settings::diagonal([2, 1, 1]);
    let run = |engine: &dyn Fn(&Request<'_>) -> qemicore_common::Result<Sample>| {
        force_constants::compute(
            &Ctx::new(),
            &model.crystal,
            &model.masses,
            &settings,
            |_, r| engine(r),
        )
        .expect_err("refused")
    };
    let failed = run(&|_| {
        Err(QError::ScfNoConvergence {
            iterations: 7,
            residual: 1e-3,
            threshold: 1e-8,
            stage: "scf".into(),
        })
    });
    assert_eq!(failed.code(), "SCF_NO_CONV");
    let short = run(&|_| {
        Ok(Sample {
            energy: 0.0,
            forces: vec![[0.0; 3]],
        })
    });
    assert_eq!(short.code(), "INVALID_INPUT");
    assert!(short.to_string().contains("phonons.forces"), "{short}");
    for bad in [f64::NAN, f64::INFINITY] {
        let force = run(&|r| {
            let mut sample = zero_forces(r);
            sample.forces[1][2] = bad;
            Ok(sample)
        });
        assert_eq!(force.code(), "NUMERIC");
        let energy = run(&|r| {
            Ok(Sample {
                energy: bad,
                ..zero_forces(r)
            })
        });
        assert_eq!(energy.code(), "NUMERIC");
    }
}

/// The workspace is admitted against the memory budget before the first
/// evaluation, and released whether the calculation succeeds or not.
#[test]
fn the_workspace_is_admitted_before_the_first_evaluation() {
    let model = chain();
    let settings = Settings::diagonal([10, 5, 5]);
    // 250 atoms: two 750 × 750 matrices of doubles and the rest.
    let needed = workspace_bytes(1, 250);
    assert!(needed > 2 * 8 * 750 * 750);
    assert!(workspace_bytes(1, MAX_SUPERCELL_ATOMS) < 160 << 20);

    let calls = Cell::new(0_usize);
    let tight = Ctx::new().with_memory_limit(needed - 1);
    let error =
        force_constants::compute(&tight, &model.crystal, &model.masses, &settings, |_, r| {
            calls.set(calls.get() + 1);
            Ok(zero_forces(r))
        })
        .expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(calls.get(), 0);
    assert_eq!(tight.memory().used(), 0);

    let enough = Ctx::new().with_memory_limit(needed);
    let peak = Cell::new(0_u64);
    force_constants::compute(
        &enough,
        &model.crystal,
        &model.masses,
        &settings,
        |ctx, r| {
            peak.set(peak.get().max(ctx.memory().used()));
            Ok(model.evaluate([10, 5, 5], r))
        },
    )
    .expect("within budget");
    assert_eq!(peak.get(), needed);
    assert_eq!(enough.memory().used(), 0);
}

/// Cancellation stops the displacements where it is raised: no further
/// engine call, no result, nothing left reserved.
#[test]
fn cancellation_stops_the_displacements() {
    let model = chain();
    let settings = Settings::diagonal([3, 1, 1]);
    for stop in [0_usize, 1, 4, 6] {
        let ctx = Ctx::new();
        let calls = Cell::new(0_usize);
        if stop == 0 {
            ctx.cancel_token().cancel();
        }
        let error =
            force_constants::compute(&ctx, &model.crystal, &model.masses, &settings, |ctx, r| {
                calls.set(calls.get() + 1);
                if calls.get() == stop {
                    ctx.cancel_token().cancel();
                }
                Ok(model.evaluate([3, 1, 1], r))
            })
            .expect_err("cancelled");
        assert_eq!(error.code(), "CANCELLED", "stop {stop}");
        assert_eq!(calls.get(), stop);
        assert_eq!(ctx.memory().used(), 0);
    }

    // The analyses check it too.
    let constants = force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &settings,
        model.engine([3, 1, 1]),
    )
    .expect("force constants");
    let live = Ctx::new();
    let sampled = mesh::sample(&live, &constants, [4, 1, 1]).expect("mesh");
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        mesh::sample(&ctx, &constants, [4, 1, 1])
            .expect_err("mesh")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        dos::broaden(&ctx, &sampled, 1e-4).expect_err("dos").code(),
        "CANCELLED"
    );
    assert_eq!(
        thermo::harmonic(&ctx, &sampled, &[300.0], 1e-2)
            .expect_err("thermo")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        dynamical::solve(&ctx, &constants, [0.1, 0.0, 0.0])
            .expect_err("modes")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        dispersion::sound(&ctx, &constants, [1.0, 0.0, 0.0])
            .expect_err("sound")
            .code(),
        "CANCELLED"
    );
}

/// Malformed requests to the analyses.
#[test]
fn malformed_analysis_requests_are_refused() {
    let model = chain();
    let ctx = Ctx::new();
    let constants = force_constants::compute(
        &ctx,
        &model.crystal,
        &model.masses,
        &Settings::diagonal([4, 1, 1]),
        model.engine([4, 1, 1]),
    )
    .expect("force constants");
    let invalid = |error: QError| assert_eq!(error.code(), "INVALID_INPUT", "{error}");

    invalid(dynamical::solve(&ctx, &constants, [f64::NAN, 0.0, 0.0]).expect_err("q"));
    invalid(dynamical::matrix(&constants, [0.0, f64::INFINITY, 0.0]).expect_err("q"));
    invalid(mesh::sample(&ctx, &constants, [4, 0, 1]).expect_err("zero division"));
    invalid(mesh::sample(&ctx, &constants, [65, 64, 64]).expect_err("too many points"));
    invalid(mesh::sample(&ctx, &constants, [usize::MAX, 2, 2]).expect_err("overflow"));

    let sampled = mesh::sample(&ctx, &constants, [8, 1, 1]).expect("mesh");
    for width in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        invalid(dos::broaden(&ctx, &sampled, width).expect_err("width"));
    }
    // A width a billionth of the band needs more grid points than allowed.
    invalid(dos::broaden(&ctx, &sampled, 1e-9 * sampled.highest()).expect_err("too narrow"));

    for temperatures in [[-1.0], [f64::NAN], [f64::INFINITY]] {
        invalid(thermo::harmonic(&ctx, &sampled, &temperatures, 1e-2).expect_err("temperature"));
    }
    for threshold in [-1.0, f64::NAN] {
        invalid(thermo::harmonic(&ctx, &sampled, &[300.0], threshold).expect_err("threshold"));
    }

    let vertex = |label: &str, q: [f64; 3]| Vertex {
        label: label.into(),
        q,
    };
    let paths = [
        Path {
            vertices: vec![vertex("Γ", [0.0; 3])],
            intervals: 4,
        },
        Path {
            vertices: vec![vertex("Γ", [0.0; 3]), vertex("X", [0.5, 0.0, 0.0])],
            intervals: 0,
        },
        Path {
            vertices: vec![vertex("Γ", [0.0; 3]), vertex("?", [f64::NAN, 0.0, 0.0])],
            intervals: 4,
        },
        Path {
            vertices: vec![vertex("Γ", [0.0; 3]), vertex("X", [0.5, 0.0, 0.0])],
            intervals: 100_000,
        },
    ];
    for path in &paths {
        invalid(dispersion::along(&ctx, &constants, path).expect_err("path"));
    }
    for direction in [[0.0; 3], [f64::NAN, 0.0, 0.0]] {
        invalid(dispersion::sound(&ctx, &constants, direction).expect_err("direction"));
    }
}

/// The whole driver once: the path with its vertices and exact flags, and
/// the statement of what is not included on every result it returns.
#[test]
fn the_driver_states_what_it_omits_on_every_result() {
    let model = chain();
    let ctx = Ctx::new();
    let top = 2.0 * (SPRING / phonons_support::electron_masses(MASS)).sqrt();
    let mut settings =
        phonons::Settings::new([[4, 0, 0], [0, 1, 0], [0, 0, 1]], [8, 1, 1], 0.05 * top);
    assert_eq!(settings.temperatures, vec![0.0, 298.15]);
    settings.path = Some(Path {
        vertices: vec![
            Vertex {
                label: "Γ".into(),
                q: [0.0; 3],
            },
            Vertex {
                label: "X".into(),
                q: [0.5, 0.0, 0.0],
            },
            Vertex {
                label: "Γ'".into(),
                q: [1.0, 0.0, 0.0],
            },
        ],
        intervals: 4,
    });
    settings.sound_directions = vec![[1.0, 0.0, 0.0]];
    let result = phonons::run(
        &ctx,
        &model.crystal,
        &model.masses,
        &settings,
        model.engine([4, 1, 1]),
    )
    .expect("phonons");
    assert_eq!(ctx.memory().used(), 0);

    let expected: Vec<String> = OMITTED.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(expected.len(), 3);
    assert!(expected[0].contains("non-analytic") && expected[0].contains("LO-TO"));
    assert!(expected[1].contains("anharmonicity"));
    assert!(expected[2].contains("perturbation theory"));
    let dispersion = result.dispersion.as_ref().expect("a path was given");
    for omitted in [
        &result.omitted,
        &result.force_constants.omitted,
        &result.gamma.omitted,
        &result.mesh.omitted,
        &result.density_of_states.omitted,
        &result.thermodynamics.omitted,
        &dispersion.omitted,
        &result.sound[0].omitted,
    ] {
        assert_eq!(omitted, &expected);
    }

    // The path: nine points, the vertices where they were put, bit for bit.
    assert_eq!(dispersion.points.len(), 9);
    assert_eq!(
        dispersion.vertices,
        vec![
            (0, "Γ".to_string()),
            (4, "X".to_string()),
            (8, "Γ'".to_string())
        ]
    );
    assert_eq!(dispersion.points[4], [0.5, 0.0, 0.0]);
    assert_eq!(dispersion.points[8], [1.0, 0.0, 0.0]);
    // Distances in Bohr⁻¹: the zone is 2π/a long.
    let zone = std::f64::consts::TAU / SPACING;
    for (index, distance) in dispersion.distance.iter().enumerate() {
        assert!((distance - zone * index as f64 / 8.0).abs() < 1e-12);
    }
    // q = j/8: the even ones are commensurate with four cells.
    let exact: Vec<bool> = (0..9).map(|j| j % 2 == 0).collect();
    assert_eq!(dispersion.exact, exact);
    for (q, frequencies) in dispersion.points.iter().zip(&dispersion.frequencies) {
        let expected = top * (std::f64::consts::PI * q[0]).sin().abs();
        assert_eq!(frequencies.len(), 3);
        for found in frequencies {
            assert!((found * found.abs() - expected * expected).abs() < 1e-10 * top * top);
        }
    }

    assert!(result.gamma.exact);
    assert_eq!(result.mesh.exact_points, 4);
    assert_eq!(result.thermodynamics.states.len(), 2);
    assert!((result.density_of_states.integral - 3.0).abs() < 1e-10);
    assert_eq!(result.force_constants.evaluations, 6);
    // A stable, relaxed chain inside its supercell has nothing to warn of.
    assert_eq!(result.warnings, Vec::<String>::new());

    // The unstable chain is returned, with its warning.
    let unstable = Springs::chain(SPACING, MASS, &[SPRING, -0.5 * SPRING]);
    let mut settings =
        phonons::Settings::new([[8, 0, 0], [0, 1, 0], [0, 0, 1]], [10, 1, 1], 0.05 * top);
    let result = phonons::run(
        &ctx,
        &unstable.crystal,
        &unstable.masses,
        &settings,
        unstable.engine([8, 1, 1]),
    )
    .expect("an unstable crystal is still a result");
    assert_eq!(result.thermodynamics.imaginary_modes, 12);
    assert_eq!(result.warnings.len(), 1);
    assert!(
        result.warnings[0].contains("imaginary"),
        "{}",
        result.warnings[0]
    );
    assert!(result.density_of_states.negative_weight > 0.3 * 3.0);
    // Asking for its sound velocity is the refusal.
    settings.sound_directions = vec![[1.0, 0.0, 0.0]];
    let error = phonons::run(
        &ctx,
        &unstable.crystal,
        &unstable.masses,
        &settings,
        unstable.engine([8, 1, 1]),
    )
    .expect_err("no sound velocity");
    assert_eq!(error.code(), "UNSUPPORTED");
}
