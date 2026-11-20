//! Constrained RPA: thread-count independence, refusals by name, memory
//! admission and cancellation.
//!
//! Two refusals are inherited and tested where they are made
//! (`robustness.rs`): a spin-polarised ground state is refused by
//! `bloch::run`, and a set of states with fewer points than the mesh — a
//! symmetry-reduced mesh — by `Bloch::new`. Nothing here can be reached with
//! either.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use qemicore_wannier::{
    CMatrix,
    bloch::Bloch,
    crpa::{self, Screening},
    interactions,
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements},
};

const CENTRES: [([f64; 3], f64); 5] = [
    ([0.0, 0.0, 0.0], 0.8),
    ([0.5, 0.0, 0.0], 0.7),
    ([0.0, 0.5, 0.0], 0.9),
    ([0.0, 0.0, 0.5], 0.75),
    ([0.5, 0.5, 0.5], 0.85),
];

fn states(ctx: &Ctx, occupation: impl Fn(usize, usize) -> f64) -> Bloch {
    let built = common::five([2, 2, 2], 1).build(ctx);
    common::occupied(ctx, &built.bloch, occupation)
}

fn insulating(ctx: &Ctx) -> Bloch {
    states(ctx, |_, band| f64::from(u8::from(band < 2)))
}

fn localised(ctx: &Ctx, bloch: &Bloch, bands: std::ops::Range<usize>) -> Wannier {
    let trials: Vec<Trial> = bands
        .clone()
        .map(|n| Trial::gaussian(CENTRES[n].0, 0, 0, CENTRES[n].1))
        .collect();
    let overlaps = overlaps::run(ctx, bloch, bands, &trials).unwrap();
    let controls = mlwf::Controls {
        reality_check: false,
        ..mlwf::Controls::default()
    };
    mlwf::run(ctx, bloch, &overlaps, &controls).unwrap()
}

fn controls(screening: Screening) -> crpa::Controls {
    crpa::Controls {
        screening,
        bands: 5,
        cutoff: 1.8,
        band_step: 1,
        cutoff_step: 0.4,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 0,
            exchange: true,
        },
    }
}

fn sum(bands: usize, cutoff: f64, target: &[usize]) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff,
        target: target.to_vec(),
        elements: Elements::Automatic,
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

/// Every number of the polarisation by both routes and of the screened
/// interaction with its sequences, as bits.
fn fingerprint(bloch: &Bloch, wannier: &Wannier) -> Vec<u64> {
    let ctx = Ctx::new();
    let mut bits = Vec::new();
    for elements in [Elements::Transform, Elements::Coefficients] {
        let p = polarisation::run(
            &ctx,
            bloch,
            &polarisation::Controls {
                elements,
                ..sum(5, 1.5, &[1, 2])
            },
        )
        .unwrap();
        for point in &p.points {
            bits.extend(
                point
                    .matrix
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
            );
        }
    }
    let screened = crpa::run(&ctx, bloch, wannier, &controls(Screening::Constrained)).unwrap();
    let v = &screened.interactions;
    let record = v.screening.as_ref().unwrap();
    bits.extend(v.density.iter().chain(&v.exchange).map(|x| x.to_bits()));
    for rung in record.band_sequence.iter().chain(&record.cutoff_sequence) {
        bits.extend(rung.onsite.iter().map(|x| x.to_bits()));
    }
    bits.push(record.smallest_pivot.to_bits());
    bits.push(record.head.unwrap().inverse_dielectric.to_bits());
    bits
}

#[test]
fn results_are_bitwise_independent_of_the_thread_count() {
    let ctx = Ctx::new();
    let bloch = insulating(&ctx);
    let wannier = localised(&ctx, &bloch, 1..3);
    let reference = pool(1).install(|| fingerprint(&bloch, &wannier));
    assert!(reference.len() > 2000);
    for threads in [2, 8] {
        assert_eq!(
            pool(threads).install(|| fingerprint(&bloch, &wannier)),
            reference
        );
    }
}

fn unsupported(error: &QError, name: &str) -> bool {
    matches!(error, QError::Unsupported { what, .. } if what.contains(name))
}

fn invalid(error: &QError, name: &str) -> bool {
    matches!(error, QError::InvalidInput { field, .. } if field == name)
}

#[test]
fn metals_entangled_targets_and_occupations_out_of_range_are_refused_by_name() {
    let ctx = Ctx::new();
    // Band 1 half filled at one mesh point: a Fermi surface.
    let metal = states(&ctx, |k, band| match band {
        0 => 1.0,
        1 => {
            if k == 3 {
                0.5
            } else {
                1.0
            }
        }
        _ => 0.0,
    });
    let error = polarisation::run(&ctx, &metal, &sum(5, 1.5, &[])).unwrap_err();
    assert!(
        unsupported(&error, "the polarisation of a metal"),
        "{error:?}"
    );
    // The RPA of that metal through the method is refused the same way …
    let inside = localised(&ctx, &metal, 1..3);
    let error = crpa::run(&ctx, &metal, &inside, &controls(Screening::Full)).unwrap_err();
    assert!(
        unsupported(&error, "the polarisation of a metal"),
        "{error:?}"
    );
    // … constrained RPA with the metallic band in the target is accepted …
    let accepted = crpa::run(&ctx, &metal, &inside, &controls(Screening::Constrained)).unwrap();
    assert_eq!(
        accepted.interactions.screening.as_ref().unwrap().target,
        vec![1, 2]
    );
    // … and with the metallic band outside the target it is refused.
    let lowest = states(&ctx, |k, band| match band {
        0 if k == 3 => 0.5,
        0 => 1.0,
        _ => 0.0,
    });
    let outside = localised(&ctx, &lowest, 1..3);
    let error = crpa::run(&ctx, &lowest, &outside, &controls(Screening::Constrained)).unwrap_err();
    assert!(
        unsupported(&error, "the polarisation of a metal"),
        "{error:?}"
    );
    // Occupations that do not follow the energies: a full band above an
    // empty one is a transition downhill.
    let inverted = states(&ctx, |_, band| f64::from(u8::from(band == 0 || band == 2)));
    let error = polarisation::run(&ctx, &inverted, &sum(5, 1.5, &[])).unwrap_err();
    assert!(
        unsupported(&error, "the polarisation of a metal"),
        "{error:?}"
    );
    // Methfessel–Paxton or cold smearing: occupations outside [0, 1].
    let overfull = states(&ctx, |_, band| if band < 2 { 1.04 } else { -0.02 });
    let error = polarisation::run(&ctx, &overfull, &sum(5, 1.5, &[0, 1, 2, 3, 4])).unwrap_err();
    assert!(
        unsupported(&error, "occupations outside [0, 1]"),
        "{error:?}"
    );

    // Two functions with weight in three bands: an entangled subspace, now
    // screened by the projected polarisation — but its bands must lie inside
    // the lowest band count of the sequence, and band 3 does not.
    let bloch = insulating(&ctx);
    let mut entangled = localised(&ctx, &bloch, 1..3);
    let (c, s) = (0.8, 0.6);
    for gauge in &mut entangled.gauge {
        let mut mixed = CMatrix::zeros(5, 2);
        for j in 0..2 {
            mixed.set(1, j, gauge.get(1, j));
            mixed.set(2, j, gauge.get(2, j).scale(c));
            mixed.set(3, j, gauge.get(2, j).scale(s));
        }
        *gauge = mixed;
    }
    let error = crpa::run(&ctx, &bloch, &entangled, &controls(Screening::Constrained)).unwrap_err();
    assert!(invalid(&error, "wannier.crpa.bands"), "{error:?}");
    // Mixed into bands 0 to 2 instead, it is computed and labelled so.
    let mut inside = localised(&ctx, &bloch, 1..3);
    for gauge in &mut inside.gauge {
        let mut mixed = CMatrix::zeros(5, 2);
        for j in 0..2 {
            mixed.set(0, j, gauge.get(1, j).scale(s));
            mixed.set(1, j, gauge.get(1, j).scale(c));
            mixed.set(2, j, gauge.get(2, j));
        }
        *gauge = mixed;
    }
    let projected = crpa::run(&ctx, &bloch, &inside, &controls(Screening::Constrained)).unwrap();
    let record = projected.interactions.screening.as_ref().unwrap();
    let weights = record.projected.as_ref().unwrap();
    assert_eq!(weights.bands, vec![0, 1, 2]);
    assert!(weights.mixed_states > 0 && weights.reduced_transitions > 0 && !record.equals_rpa);
    // The RPA interaction between the same functions needs no target.
    assert!(crpa::run(&ctx, &bloch, &entangled, &controls(Screening::Full)).is_ok());
}

#[test]
fn settings_that_cannot_give_a_converged_or_resolved_result_are_refused() {
    let ctx = Ctx::new();
    let bloch = insulating(&ctx);
    let wannier = localised(&ctx, &bloch, 1..3);
    let base = controls(Screening::Constrained);
    let refused =
        |changed: crpa::Controls| crpa::run(&ctx, &bloch, &wannier, &changed).unwrap_err();
    // Steps of the two sequences.
    for band_step in [0, 3, usize::MAX] {
        let error = refused(crpa::Controls { band_step, ..base });
        assert!(
            invalid(&error, "wannier.crpa.band_step"),
            "{band_step}: {error:?}"
        );
    }
    for cutoff_step in [0.0, -0.1, 0.9, f64::NAN] {
        let error = refused(crpa::Controls {
            cutoff_step,
            ..base
        });
        assert!(
            invalid(&error, "wannier.crpa.cutoff_step"),
            "{cutoff_step}: {error:?}"
        );
    }
    // A cutoff step that adds no plane wave measures nothing: on this mesh
    // none lies between 1.2 and 1.5 Ha.
    for (cutoff, cutoff_step) in [(1.8, 1e-7), (1.5, 0.3)] {
        let error = refused(crpa::Controls {
            cutoff,
            cutoff_step,
            ..base
        });
        assert!(invalid(&error, "wannier.crpa.cutoff_step"), "{error:?}");
    }
    // Target bands outside the lowest band count of the sequence.
    let error = refused(crpa::Controls { bands: 4, ..base });
    assert!(invalid(&error, "wannier.crpa.bands"), "{error:?}");
    // More bands than the Bloch set holds.
    let error = refused(crpa::Controls { bands: 6, ..base });
    assert!(invalid(&error, "wannier.polarisation.bands"), "{error:?}");
    // Too few empty bands: the lowest band count holds only full bands.
    let filled = localised(&ctx, &bloch, 0..2);
    let error = crpa::run(&ctx, &bloch, &filled, &crpa::Controls { bands: 4, ..base }).unwrap_err();
    assert!(
        matches!(&error, QError::InvalidInput { message, .. } if message.contains("too few empty bands")),
        "{error:?}"
    );
    let error = polarisation::run(&ctx, &bloch, &sum(2, 1.5, &[])).unwrap_err();
    assert!(
        matches!(&error, QError::InvalidInput { message, .. } if message.contains("too few empty bands")),
        "{error:?}"
    );
    // … and every transition of the lowest band count inside the target.
    let all = localised(&ctx, &bloch, 0..3);
    let error = crpa::run(&ctx, &bloch, &all, &base).unwrap_err();
    assert!(
        matches!(&error, QError::InvalidInput { message, .. } if message.contains("nothing would screen")),
        "{error:?}"
    );
    // A dielectric matrix over the ceiling of 2048 plane waves.
    assert_eq!(polarisation::MAX_PLANE_WAVES, 2048);
    let error = refused(crpa::Controls {
        cutoff: 80.0,
        cutoff_step: 1.0,
        ..base
    });
    assert!(
        unsupported(&error, "more than 2048 plane waves"),
        "{error:?}"
    );
    // A cutoff the grids cannot resolve: by transform the cell grid, by
    // coefficients the supercell grid of the Wannier densities.
    let error = refused(crpa::Controls {
        cutoff: 30.0,
        cutoff_step: 1.0,
        elements: Elements::Transform,
        ..base
    });
    assert!(
        unsupported(&error, "the cell grid cannot resolve"),
        "{error:?}"
    );
    let error = refused(crpa::Controls {
        cutoff: 20.0,
        cutoff_step: 1.0,
        elements: Elements::Coefficients,
        ..base
    });
    assert!(
        unsupported(&error, "beyond the Nyquist planes"),
        "{error:?}"
    );
    // Malformed sums.
    for (bands, cutoff, target) in [
        (5, 0.0, vec![]),
        (5, f64::INFINITY, vec![]),
        (0, 1.5, vec![]),
        (5, 1.5, vec![2, 1]),
        (5, 1.5, vec![1, 1]),
        (5, 1.5, vec![5]),
    ] {
        let error = polarisation::run(&ctx, &bloch, &sum(bands, cutoff, &target)).unwrap_err();
        assert!(
            matches!(error, QError::InvalidInput { .. }),
            "{bands} {cutoff} {target:?}"
        );
    }
    for counts in [&[][..], &[3, 3, 5], &[4, 3, 5], &[3, 4], &[0, 5]] {
        let error = polarisation::ladder(&ctx, &bloch, &sum(5, 1.5, &[]), counts).unwrap_err();
        assert!(invalid(&error, "wannier.polarisation.bands"), "{counts:?}");
    }

    // A supplied polarisation is checked before it screens anything.
    let p = polarisation::run(&ctx, &bloch, &sum(5, 1.5, &[1, 2])).unwrap();
    assert!(invalid(
        &p.truncated(2.0).unwrap_err(),
        "wannier.polarisation.cutoff"
    ));
    let settings = base.interactions;
    let screen = |changed: &polarisation::Polarisation| {
        crpa::screen(&ctx, &bloch, &wannier, changed, &settings).unwrap_err()
    };
    let mut skewed = p.clone();
    let value = skewed.points[1].matrix.get(1, 0) + Complex::new(0.0, 1e-3);
    skewed.points[1].matrix.set(1, 0, value);
    assert!(invalid(&screen(&skewed), "wannier.polarisation"));
    let mut positive = p.clone();
    positive.points[1].matrix.set(0, 0, Complex::real(0.05));
    assert!(matches!(screen(&positive), QError::Numeric { .. }));
    let mut mislabelled = p.clone();
    mislabelled.points[2].squares[0] *= 1.01;
    assert!(invalid(&screen(&mislabelled), "wannier.polarisation"));
    let mut short = p.clone();
    short.points.pop();
    assert!(invalid(&screen(&short), "wannier.polarisation"));
    let mut other = p.clone();
    other.mesh = [4, 2, 1];
    assert!(invalid(&screen(&other), "wannier.polarisation"));
    // A symmetry-reduced mesh cannot reach any of this: a set of states
    // with fewer points than the mesh is refused where it is built.
    let reduced = Bloch::new(
        &ctx,
        *bloch.lattice(),
        bloch.mesh(),
        bloch.grid(),
        (0..7).map(|k| bloch.eigenvalues(k).to_vec()).collect(),
        (0..7).map(|k| bloch.occupations(k).to_vec()).collect(),
        (0..7).map(|k| bloch.modes(k).to_vec()).collect(),
        (0..7)
            .map(|k| (0..5).map(|n| bloch.coefficients(k, n).to_vec()).collect())
            .collect(),
    )
    .unwrap_err();
    assert!(
        matches!(&reduced, QError::InvalidInput { message, .. } if message.contains("never symmetry-reduced")),
        "{reduced:?}"
    );
    // A gauge of another Bloch set.
    let mut foreign = wannier.clone();
    foreign.gauge.pop();
    assert!(invalid(
        &crpa::run(&ctx, &bloch, &foreign, &base).unwrap_err(),
        "wannier.gauge"
    ));
}

#[test]
fn memory_limits_and_cancellation_are_reported() {
    let ctx = Ctx::new();
    let bloch = insulating(&ctx);
    let wannier = localised(&ctx, &bloch, 1..3);
    let p = polarisation::run(&ctx, &bloch, &sum(5, 1.5, &[1, 2])).unwrap();
    let settings = controls(Screening::Constrained);

    let starved = Ctx::new().with_memory_limit(512);
    let exceeded = |error: QError| matches!(error, QError::MemoryExceeded { .. });
    for elements in [Elements::Transform, Elements::Coefficients] {
        let controls = polarisation::Controls {
            elements,
            ..sum(5, 1.5, &[])
        };
        assert!(exceeded(
            polarisation::run(&starved, &bloch, &controls).unwrap_err()
        ));
    }
    assert!(exceeded(
        crpa::run(&starved, &bloch, &wannier, &settings).unwrap_err()
    ));
    assert!(exceeded(
        crpa::screen(&starved, &bloch, &wannier, &p, &settings.interactions).unwrap_err()
    ));
    assert!(exceeded(
        polarisation::matrix_elements(&starved, &bloch, (0, 0), (1, 2), &[[0, 0, 0]]).unwrap_err()
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let stopped = |error: QError| matches!(error, QError::Cancelled { .. });
    assert!(stopped(
        polarisation::run(&cancelled, &bloch, &sum(5, 1.5, &[])).unwrap_err()
    ));
    assert!(stopped(
        crpa::run(&cancelled, &bloch, &wannier, &settings).unwrap_err()
    ));
    assert!(stopped(
        crpa::screen(&cancelled, &bloch, &wannier, &p, &settings.interactions).unwrap_err()
    ));
    assert!(stopped(
        crpa::inverse_dielectric(&cancelled, &p.points[1]).unwrap_err()
    ));
    assert!(stopped(
        polarisation::matrix_elements(&cancelled, &bloch, (0, 0), (1, 2), &[[0, 0, 0]])
            .unwrap_err()
    ));
}

#[test]
fn the_automatic_route_never_takes_a_transform_the_grid_cannot_hold() {
    let ctx = Ctx::new();
    // Three plane waves along a chain in a cell so thin that every plane
    // wave inside the cutoff lies along the chain: thirteen of them, reaching
    // six reciprocal vectors, on a grid of eight points that resolves five.
    let modes = vec![[-1, 0, 0], [0, 0, 0], [1, 0, 0]];
    let mut stream = common::Stream(3);
    let unitary = common::random_unitary(&ctx, 3, &mut stream);
    let states: Vec<Vec<Complex>> = (0..3)
        .map(|n| (0..3).map(|g| unitary.get(g, n)).collect())
        .collect();
    let bloch = Bloch::new(
        &ctx,
        common::lattice([[4.0, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]]),
        [1, 1, 1],
        [8, 1, 1],
        vec![vec![-0.5, 0.2, 0.9]],
        vec![vec![1.0, 0.0, 0.0]],
        vec![modes],
        vec![states],
    )
    .unwrap();
    let controls = |elements: Elements| polarisation::Controls {
        elements,
        ..sum(3, 45.0, &[])
    };
    let by_coefficients =
        polarisation::run(&ctx, &bloch, &controls(Elements::Coefficients)).unwrap();
    assert_eq!(by_coefficients.points[0].vectors.len(), 13);
    // By the two operation counts alone the transform would be taken:
    // 13 plane waves × 3 coefficients against 8 grid points × log₂ 8.
    let (basis, waves) = (
        by_coefficients.points[0].vectors.len(),
        bloch.modes(0).len(),
    );
    assert!(basis * waves > 8 * 3);
    let refused = polarisation::run(&ctx, &bloch, &controls(Elements::Transform)).unwrap_err();
    assert!(
        unsupported(&refused, "the cell grid cannot resolve"),
        "{refused:?}"
    );
    let automatic = polarisation::run(&ctx, &bloch, &controls(Elements::Automatic)).unwrap();
    assert_eq!(automatic, by_coefficients);
    // The matrix is not empty: the reference is the double sum.
    let reference = common::dense_polarisation(&bloch, 3, &[], 0, &automatic.points[0].vectors);
    let mut worst: f64 = 0.0;
    let mut largest: f64 = 0.0;
    for (a, b) in automatic.points[0]
        .matrix
        .as_slice()
        .iter()
        .zip(reference.as_slice())
    {
        worst = worst.max((*a - *b).abs());
        largest = largest.max(b.abs());
    }
    assert!(worst < 1e-14 && largest > 1e-3, "{worst:e} {largest:e}");
}
