//! Refusals, memory admission, cancellation and thread-count independence.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use common::{Model, Orbital};
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::{pbe::Pbe, scan::Scan};
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings, Spin},
};
use qemicore_tensor::complex::Complex;
use qemicore_wannier::{
    bloch::{self, Bloch},
    disentangle, interactions, interpolate,
    mlwf::{self, Controls},
    overlaps::{self, Primitive, Trial},
    realspace,
};

/// Two orbitals per cell on a coarse basis whose grid holds products of states.
fn tiny(mesh: [usize; 3]) -> Model {
    let c = Complex::new;
    Model {
        a: 4.0,
        mesh,
        nmax: 3,
        orbitals: vec![
            Orbital {
                centre: [0.0; 3],
                width: 0.8,
            },
            Orbital {
                centre: [0.5, 0.0, 0.0],
                width: 0.8,
            },
        ],
        hoppings: vec![
            (
                [0, 0, 0],
                vec![c(-0.2, 0.0), c(-0.3, 0.0), c(-0.3, 0.0), c(0.3, 0.0)],
            ),
            (
                [0, 1, 0],
                vec![c(0.05, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(-0.04, 0.0)],
            ),
            (
                [0, -1, 0],
                vec![c(0.05, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(-0.04, 0.0)],
            ),
        ],
        seed: 9,
        grid: Some(16),
    }
}

fn trials() -> [Trial; 2] {
    [
        Trial::gaussian([0.05, 0.0, 0.02], 0, 0, 0.9),
        Trial::gaussian([0.45, 0.03, 0.0], 0, 0, 0.7),
    ]
}

fn hydrogen(ctx: &Ctx) -> Crystal {
    Crystal::new(
        ctx,
        common::lattice([[3.5, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]),
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )
    .unwrap()
}

fn hydrogen_settings() -> Settings {
    let mut settings = Settings::new(Energy::hartree(5.0), [4, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Gaussian { width: 0.03 };
    settings
}

/// Every number the pipeline produces, as bits.
fn fingerprint(bloch: &Bloch) -> Vec<u64> {
    let ctx = Ctx::new();
    let overlaps = overlaps::run(&ctx, bloch, 0..2, &trials()).unwrap();
    let wannier = mlwf::run(&ctx, bloch, &overlaps, &Controls::default()).unwrap();
    let tb = interpolate::run(&ctx, bloch, &wannier).unwrap();
    let v = interactions::run(
        &ctx,
        bloch,
        &wannier,
        &interactions::Controls {
            shells: 0,
            exchange: true,
        },
    )
    .unwrap();
    let mut bits = Vec::new();
    for row in &overlaps.m {
        for m in row {
            bits.extend(
                m.as_slice()
                    .iter()
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
            );
        }
    }
    for a in &overlaps.a {
        bits.extend(
            a.as_slice()
                .iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
        );
    }
    bits.extend(wannier.spreads.iter().map(|x| x.to_bits()));
    bits.extend(wannier.centres.iter().flatten().map(|x| x.to_bits()));
    bits.extend(wannier.reality.iter().flatten().map(|x| x.to_bits()));
    bits.extend(tb.hoppings.iter().flatten().flatten().map(|x| x.to_bits()));
    bits.extend(v.density.iter().chain(&v.exchange).map(|x| x.to_bits()));
    bits
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn results_are_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let built = tiny([2, 2, 2]).build(&ctx);
    let reference = pool(1).install(|| fingerprint(&built.bloch));
    assert!(reference.len() > 500);
    for threads in [2, 8] {
        assert_eq!(
            pool(threads).install(|| fingerprint(&built.bloch)),
            reference
        );
    }
    // The plane-wave states themselves, from the same ground state.
    let ground = scf::run(&ctx, &hydrogen(&ctx), &Pbe, &hydrogen_settings()).unwrap();
    assert!(ground.converged);
    let controls = bloch::Controls {
        mesh: [4, 1, 1],
        bands: 2,
        davidson: None,
    };
    let state_bits = |threads: usize| -> Vec<u64> {
        let states = pool(threads).install(|| bloch::run(&ctx, &ground, &controls).unwrap());
        let mut bits = Vec::new();
        for k in 0..states.kpoints() {
            bits.extend(states.eigenvalues(k).iter().map(|x| x.to_bits()));
            for band in 0..2 {
                bits.extend(
                    states
                        .coefficients(k, band)
                        .iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
                );
            }
        }
        bits
    };
    let serial = state_bits(1);
    assert_eq!(state_bits(2), serial);
    assert_eq!(state_bits(8), serial);
}

#[test]
fn ground_states_the_construction_cannot_use_are_refused() {
    let ctx = Ctx::new();
    let crystal = hydrogen(&ctx);
    let controls = bloch::Controls {
        mesh: [4, 1, 1],
        bands: 1,
        davidson: None,
    };
    // One cycle is not a converged potential.
    let mut settings = hydrogen_settings();
    settings.max_iterations = 1;
    let unconverged = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
    assert!(!unconverged.converged);
    let error = bloch::run(&ctx, &unconverged, &controls).unwrap_err();
    assert!(matches!(&error, QError::InvalidInput { field, .. } if field == "wannier.ground"));
    // Two spin channels are refused by name, converged or not.
    settings.spin = Spin::Collinear {
        initial_moment: 1.0,
        fixed_moment: None,
    };
    let polarised = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
    let error = bloch::run(&ctx, &polarised, &controls).unwrap_err();
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("spin-polarised")));
    // A meta-GGA Hamiltonian has a term the rebuilt one would not carry.
    let mut meta = hydrogen_settings();
    meta.allow_functional_mismatch = true;
    let scan = scf::run(&ctx, &crystal, &Scan, &meta).unwrap();
    assert!(scan.kinetic_potential().is_some());
    let error = bloch::run(&ctx, &scan, &controls).unwrap_err();
    assert!(matches!(&error, QError::Unsupported { what, .. } if what.contains("meta-GGA")));
    // Mesh and band count.
    let ground = scf::run(&ctx, &crystal, &Pbe, &hydrogen_settings()).unwrap();
    for (mesh, bands) in [
        ([0, 1, 1], 1),
        ([4, 1, 1], 0),
        ([4096, 2, 1], 1),
        ([2, 1, 1], 100_000),
    ] {
        let bad = bloch::Controls {
            mesh,
            bands,
            davidson: None,
        };
        assert!(bloch::run(&ctx, &ground, &bad).is_err(), "{mesh:?} {bands}");
    }
    // A cancelled context and a budget too small for one plane-wave block.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        bloch::run(&cancelled, &ground, &controls).unwrap_err(),
        QError::Cancelled { .. }
    ));
    let starved = Ctx::new().with_memory_limit(1024);
    assert!(matches!(
        bloch::run(&starved, &ground, &controls).unwrap_err(),
        QError::MemoryExceeded { .. }
    ));
}

#[test]
fn malformed_inputs_are_refused_at_every_stage() {
    let ctx = Ctx::new();
    let model = tiny([2, 2, 2]);
    let built = model.build(&ctx);
    let bloch = &built.bloch;
    let parts = |k: usize| {
        (
            bloch.eigenvalues(k).to_vec(),
            bloch.occupations(k).to_vec(),
            bloch.modes(k).to_vec(),
            (0..2)
                .map(|n| bloch.coefficients(k, n).to_vec())
                .collect::<Vec<_>>(),
        )
    };
    let rebuild = |count: usize, damage: &dyn Fn(&mut Vec<Vec<Vec<Complex>>>)| {
        let (mut e, mut f, mut g, mut c) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for k in 0..count {
            let (a, b, m, v) = parts(k);
            e.push(a);
            f.push(b);
            g.push(m);
            c.push(v);
        }
        damage(&mut c);
        Bloch::new(
            &ctx,
            *bloch.lattice(),
            bloch.mesh(),
            bloch.grid(),
            e,
            f,
            g,
            c,
        )
    };
    assert!(rebuild(8, &|_| {}).is_ok());
    // A symmetry-reduced set — fewer points than the mesh — is not a full mesh.
    let reduced = rebuild(4, &|_| {}).unwrap_err();
    assert!(format!("{reduced:?}").contains("never symmetry-reduced"));
    // States that are not orthonormal, or not finite.
    assert!(rebuild(8, &|c| c[3][1] = c[3][0].clone()).is_err());
    assert!(rebuild(8, &|c| c[0][0][0] = Complex::new(f64::NAN, 0.0)).is_err());

    // Overlaps: band ranges and trial functions.
    let good = trials();
    assert!(overlaps::run(&ctx, bloch, 0..0, &good).is_err());
    assert!(overlaps::run(&ctx, bloch, 0..3, &good).is_err());
    assert!(overlaps::run(&ctx, bloch, 0..1, &good).is_err());
    assert!(overlaps::run(&ctx, bloch, 0..2, &[]).is_err());
    let bad_trials = [
        Trial::gaussian([0.0; 3], 3, 0, 1.0),
        Trial::gaussian([0.0; 3], 1, 3, 1.0),
        Trial::gaussian([0.0; 3], 0, 0, -1.0),
        Trial::gaussian([f64::NAN, 0.0, 0.0], 0, 0, 1.0),
        Trial { terms: Vec::new() },
        Trial {
            terms: vec![(
                f64::INFINITY,
                Primitive::Gaussian {
                    centre: [0.0; 3],
                    l: 0,
                    m: 0,
                    width: 1.0,
                },
            )],
        },
    ];
    for bad in bad_trials {
        assert!(overlaps::run(&ctx, bloch, 0..2, &[good[0].clone(), bad]).is_err());
    }
    // A pseudo-atomic orbital needs the atoms of a plane-wave run.
    let atomic = overlaps::run(&ctx, bloch, 0..2, &[Trial::atomic(0, 0, 0)]).unwrap_err();
    assert!(matches!(atomic, QError::Unsupported { .. }));

    // Localisation: more states than functions, dependent trial functions, bad controls.
    let one = overlaps::run(&ctx, bloch, 0..2, &good[..1]).unwrap();
    assert!(mlwf::run(&ctx, bloch, &one, &Controls::default()).is_err());
    let same = [good[0].clone(), good[0].clone()];
    let dependent = overlaps::run(&ctx, bloch, 0..2, &same).unwrap();
    let error = mlwf::run(&ctx, bloch, &dependent, &Controls::default()).unwrap_err();
    assert!(format!("{error:?}").contains("linearly dependent"));
    let overlaps = overlaps::run(&ctx, bloch, 0..2, &good).unwrap();
    for (tolerance, step) in [
        (0.0, 0.5),
        (f64::NAN, 0.5),
        (1e-10, 0.0),
        (1e-10, f64::INFINITY),
    ] {
        let bad = Controls {
            tolerance,
            step,
            ..Controls::default()
        };
        assert!(mlwf::run(&ctx, bloch, &overlaps, &bad).is_err());
    }
    // Overlaps of another mesh do not belong to this Bloch set.
    let other = tiny([3, 2, 2]).build(&ctx);
    assert!(mlwf::run(&ctx, &other.bloch, &overlaps, &Controls::default()).is_err());
    let wannier = mlwf::run(&ctx, bloch, &overlaps, &Controls::default()).unwrap();
    assert!(interpolate::run(&ctx, &other.bloch, &wannier).is_err());
    assert!(
        interactions::run(
            &ctx,
            &other.bloch,
            &wannier,
            &interactions::Controls::default()
        )
        .is_err()
    );
    assert!(realspace::wannier_function(&ctx, bloch, &wannier.gauge, 2).is_err());
    // Disentanglement controls and windows.
    let windows = disentangle::Windows {
        outer: (-1.0, f64::INFINITY),
        frozen: None,
    };
    let subspace = disentangle::run(
        &ctx,
        bloch,
        &overlaps,
        &windows,
        &disentangle::Controls::default(),
    )
    .unwrap();
    // With as many window states as functions there is nothing to choose:
    // Ω_I is that of the two bands.
    let (raw, _) = mlwf::evaluate(
        &overlaps,
        &vec![qemicore_tensor::dense::Matrix::<Complex>::identity(2); 8],
    )
    .unwrap();
    assert!(subspace.converged && (subspace.invariant_spread - raw.invariant).abs() < 1e-12);
    let bad = disentangle::Controls {
        mixing: 1.5,
        ..disentangle::Controls::default()
    };
    assert!(disentangle::run(&ctx, bloch, &overlaps, &windows, &bad).is_err());
    let frozen_outside = disentangle::Windows {
        outer: (-1.0, 1.0),
        frozen: Some((-2.0, 0.0)),
    };
    assert!(
        disentangle::run(
            &ctx,
            bloch,
            &overlaps,
            &frozen_outside,
            &disentangle::Controls::default()
        )
        .is_err()
    );
    // A tight-binding model that was tampered with is refused on reading.
    let tb = interpolate::run(&ctx, bloch, &wannier).unwrap();
    let text = tb.to_json().unwrap();
    assert!(
        interpolate::TightBinding::from_json(&text.replace("tight-binding/1", "tight-binding/0"))
            .is_err()
    );
    assert!(interpolate::TightBinding::from_json("{}").is_err());
    assert!(interpolate::bands(&ctx, &tb, &[[f64::NAN, 0.0, 0.0]]).is_err());
}

#[test]
fn memory_limits_cancellation_and_meshes_without_a_transform_are_reported() {
    let ctx = Ctx::new();
    let built = tiny([2, 2, 2]).build(&ctx);
    let bloch = &built.bloch;
    let overlaps = overlaps::run(&ctx, bloch, 0..2, &trials()).unwrap();
    let wannier = mlwf::run(&ctx, bloch, &overlaps, &Controls::default()).unwrap();
    let windows = disentangle::Windows {
        outer: (-1.0, f64::INFINITY),
        frozen: None,
    };

    let starved = Ctx::new().with_memory_limit(512);
    let exceeded = |error: QError| matches!(error, QError::MemoryExceeded { .. });
    assert!(exceeded(
        overlaps::run(&starved, bloch, 0..2, &trials()).unwrap_err()
    ));
    assert!(exceeded(
        mlwf::run(&starved, bloch, &overlaps, &Controls::default()).unwrap_err()
    ));
    assert!(exceeded(
        interpolate::run(&starved, bloch, &wannier).unwrap_err()
    ));
    assert!(exceeded(
        interactions::run(
            &starved,
            bloch,
            &wannier,
            &interactions::Controls::default()
        )
        .unwrap_err()
    ));
    assert!(exceeded(
        realspace::wannier_function(&starved, bloch, &wannier.gauge, 0).unwrap_err()
    ));
    assert!(exceeded(
        disentangle::run(
            &starved,
            bloch,
            &overlaps,
            &windows,
            &disentangle::Controls::default()
        )
        .unwrap_err()
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let stopped = |error: QError| matches!(error, QError::Cancelled { .. });
    assert!(stopped(
        overlaps::run(&cancelled, bloch, 0..2, &trials()).unwrap_err()
    ));
    assert!(stopped(
        mlwf::run(&cancelled, bloch, &overlaps, &Controls::default()).unwrap_err()
    ));
    assert!(stopped(
        interpolate::run(&cancelled, bloch, &wannier).unwrap_err()
    ));
    assert!(stopped(
        interactions::run(
            &cancelled,
            bloch,
            &wannier,
            &interactions::Controls::default()
        )
        .unwrap_err()
    ));
    assert!(stopped(
        disentangle::run(
            &cancelled,
            bloch,
            &overlaps,
            &windows,
            &disentangle::Controls::default()
        )
        .unwrap_err()
    ));
    assert!(stopped(
        interpolate::bands(
            &cancelled,
            &interpolate::run(&ctx, bloch, &wannier).unwrap(),
            &[[0.1; 3]]
        )
        .unwrap_err()
    ));

    // Seven mesh points along an axis: the localisation needs no transform,
    // the real-space grid of the supercell has none.
    let seven = tiny([7, 1, 1]).build(&ctx);
    let overlaps = overlaps::run(&ctx, &seven.bloch, 0..2, &trials()).unwrap();
    let without = Controls {
        reality_check: false,
        ..Controls::default()
    };
    let wannier = mlwf::run(&ctx, &seven.bloch, &overlaps, &without).unwrap();
    assert!(wannier.converged && wannier.reality.is_none());
    assert!(interpolate::run(&ctx, &seven.bloch, &wannier).is_ok());
    let refused = mlwf::run(&ctx, &seven.bloch, &overlaps, &Controls::default()).unwrap_err();
    assert!(matches!(refused, QError::Unsupported { .. }));
    assert!(matches!(
        interactions::run(
            &ctx,
            &seven.bloch,
            &wannier,
            &interactions::Controls::default()
        )
        .unwrap_err(),
        QError::Unsupported { .. }
    ));
}
