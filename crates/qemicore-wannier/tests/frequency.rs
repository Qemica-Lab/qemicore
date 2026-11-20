//! Constrained RPA at imaginary frequencies against its static limit, an
//! independent dense route and the analytic properties it must have.
//!
//! The models have real hoppings and plane waves centred on every mesh point
//! (`common::Model::build_centred`), so their states have time-reversal
//! symmetry exactly; the five-band model with complex hoppings does not, and
//! is refused at finite frequency.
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
    bloch::Bloch,
    crpa::{self, Screening},
    frequency::{self, Dynamic},
    interactions::{self, Interactions},
    mlwf::{self, Wannier},
    overlaps::{self, Trial},
    polarisation::{self, Elements, Polarisation},
};

const CENTRES: [([f64; 3], f64); 5] = [
    ([0.0, 0.0, 0.0], 0.8),
    ([0.5, 0.0, 0.0], 0.7),
    ([0.0, 0.5, 0.0], 0.9),
    ([0.0, 0.0, 0.5], 0.75),
    ([0.5, 0.5, 0.5], 0.85),
];

/// Five s orbitals with real hoppings: two low bands, full, below three
/// empty ones.
fn real_five(mesh: [usize; 3]) -> common::Model {
    let count = 5;
    let mut stream = common::Stream(41);
    let onsite = [-1.0, -0.6, 0.4, 0.8, 1.5];
    let mut home = vec![Complex::ZERO; count * count];
    for i in 0..count {
        home[i * count + i] = Complex::real(onsite[i]);
        for j in 0..i {
            let z = Complex::real((stream.next() - 0.5) * 0.12);
            home[i * count + j] = z;
            home[j * count + i] = z;
        }
    }
    let mut hoppings = vec![([0, 0, 0], home)];
    for r in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
        let block: Vec<Complex> = (0..count * count)
            .map(|_| Complex::real((stream.next() - 0.5) * 0.08))
            .collect();
        let mut transpose = vec![Complex::ZERO; count * count];
        for i in 0..count {
            for j in 0..count {
                transpose[i * count + j] = block[j * count + i];
            }
        }
        hoppings.push((r, block));
        hoppings.push((r.map(|x: i32| -x), transpose));
    }
    common::Model {
        a: 5.0,
        mesh,
        nmax: 1,
        orbitals: CENTRES
            .map(|(centre, width)| common::Orbital { centre, width })
            .to_vec(),
        hoppings,
        seed: 13,
        grid: Some(8),
    }
}

fn insulating(ctx: &Ctx, built: &common::Built, full: usize) -> Bloch {
    common::occupied(ctx, &built.bloch, |_, n| f64::from(u8::from(n < full)))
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

struct Case {
    bloch: Bloch,
    /// Functions of bands 1 (full) and 2 (empty).
    mixed: Wannier,
}

fn case(ctx: &Ctx) -> Case {
    let built = real_five([3, 3, 1]).build_centred(ctx);
    let bloch = insulating(ctx, &built, 2);
    Case {
        mixed: localised(ctx, &bloch, 1..3),
        bloch,
    }
}

const CUTOFF: f64 = 1.5;

fn controls(screening: Screening, frequencies: &[f64]) -> frequency::Controls {
    frequency::Controls {
        screening,
        bands: 5,
        cutoff: CUTOFF,
        frequencies: frequencies.to_vec(),
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: true,
        },
    }
}

fn sum(target: &[usize]) -> polarisation::Controls {
    polarisation::Controls {
        bands: 5,
        cutoff: CUTOFF,
        target: target.to_vec(),
        elements: Elements::Automatic,
    }
}

fn same_numbers(a: &Interactions, b: &Interactions) {
    assert_eq!(a.density, b.density);
    assert_eq!(a.exchange, b.exchange);
    assert_eq!(a.intersite, b.intersite);
    assert_eq!(a.imaginary, b.imaginary);
}

#[test]
fn the_static_point_is_the_static_crpa_bit_for_bit() {
    let ctx = Ctx::new();
    let case = case(&ctx);
    for (screening, target) in [
        (Screening::Constrained, vec![1, 2]),
        (Screening::Full, vec![]),
    ] {
        let dynamic = frequency::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(screening, &[0.0, 0.3, 3.0]),
        )
        .unwrap();
        let p = polarisation::run(&ctx, &case.bloch, &sum(&target)).unwrap();
        let reference = crpa::screen(
            &ctx,
            &case.bloch,
            &case.mixed,
            &p,
            &controls(screening, &[0.0]).interactions,
        )
        .unwrap();
        let still = &dynamic.points[0];
        assert_eq!(still.frequency, 0.0);
        assert_eq!(still.odd, 0.0);
        same_numbers(&still.interactions, &reference.interactions);
        assert_eq!(dynamic.bare, reference.bare);
        assert_eq!(still.interactions.kind, reference.interactions.kind);
        let record = still.interactions.screening.as_ref().unwrap();
        assert_eq!(record.target, target);
        // The method with its convergence sequences sums the same pairs in
        // stages: the same value to rounding.
        let staged = crpa::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &crpa::Controls {
                screening,
                bands: 5,
                cutoff: CUTOFF,
                band_step: 1,
                cutoff_step: 0.3,
                elements: Elements::Automatic,
                interactions: controls(screening, &[0.0]).interactions,
            },
        )
        .unwrap();
        for (a, b) in staged
            .interactions
            .density
            .iter()
            .zip(&still.interactions.density)
        {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }
}

#[test]
fn the_polarisation_at_imaginary_frequencies_equals_the_double_sum() {
    let ctx = Ctx::new();
    let case = case(&ctx);
    let target = [1, 2];
    let frequencies = [0.0, 0.4, 2.5];
    let entries = polarisation::imaginary(&ctx, &case.bloch, &sum(&target), &frequencies).unwrap();
    for entry in &entries {
        let (mut worst, mut largest, mut odd) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (q, point) in entry.polarisation.points.iter().enumerate() {
            let dense = common::dense_response(
                &case.bloch,
                5,
                &target,
                q,
                &point.vectors,
                entry.frequency,
                None,
            );
            let (even, antihermitian) = common::split_hermitian(&dense);
            let (w, l) = common::deviation(&point.matrix, &even);
            worst = worst.max(w);
            largest = largest.max(l);
            for z in antihermitian.as_slice() {
                odd = odd.max(z.abs());
            }
        }
        println!(
            "ω = {}: largest {largest:.4e}, deviation {worst:.1e}, dense odd part {:.1e}, crate odd part {:.1e}",
            entry.frequency,
            odd / largest,
            entry.odd
        );
        assert!(largest > 1e-4);
        assert!(worst <= 1e-13 * largest, "{worst:e}");
        // Time-reversal symmetry: the part odd in ω vanishes.
        assert!(
            odd <= 1e-13 * largest && entry.odd <= 1e-12,
            "{odd:e} {}",
            entry.odd
        );
    }
    // The response falls in magnitude with the frequency, element by element
    // on the diagonal.
    for q in 0..case.bloch.kpoints() {
        for g in 0..entries[0].polarisation.points[q].vectors.len() {
            let values: Vec<f64> = entries
                .iter()
                .map(|entry| entry.polarisation.points[q].matrix.get(g, g).re)
                .collect();
            assert!(values[0] <= values[1] && values[1] <= values[2] && values[2] <= 0.0);
        }
    }
}

#[test]
fn one_transition_energy_scales_the_response_by_its_lorentzian() {
    let ctx = Ctx::new();
    // Two orbitals coupled within the cell only: flat bands, every
    // transition across the same gap Δ, so P(iω) = P(0) Δ²/(Δ² + ω²).
    let model = common::Model {
        a: 5.0,
        mesh: [3, 1, 1],
        nmax: 1,
        orbitals: vec![
            common::Orbital {
                centre: [0.0, 0.0, 0.0],
                width: 0.8,
            },
            common::Orbital {
                centre: [0.5, 0.5, 0.5],
                width: 0.9,
            },
        ],
        hoppings: vec![(
            [0, 0, 0],
            vec![
                Complex::real(-0.5),
                Complex::real(0.1),
                Complex::real(0.1),
                Complex::real(0.6),
            ],
        )],
        seed: 3,
        grid: Some(8),
    };
    let built = model.build_centred(&ctx);
    let bloch = insulating(&ctx, &built, 1);
    let gap = bloch.eigenvalues(0)[1] - bloch.eigenvalues(0)[0];
    for k in 0..bloch.kpoints() {
        assert_eq!(bloch.eigenvalues(k)[1] - bloch.eigenvalues(k)[0], gap);
    }
    let wannier = localised(&ctx, &bloch, 0..1);
    let flat = polarisation::Controls {
        bands: 2,
        cutoff: CUTOFF,
        target: Vec::new(),
        elements: Elements::Automatic,
    };
    let frequencies = [0.0, 0.25, 1.0, 6.0];
    let entries = polarisation::imaginary(&ctx, &bloch, &flat, &frequencies).unwrap();
    let dynamic = frequency::run(
        &ctx,
        &bloch,
        &wannier,
        &frequency::Controls {
            bands: 2,
            frequencies: frequencies.to_vec(),
            ..controls(Screening::Full, &[])
        },
    )
    .unwrap();
    for (entry, point) in entries.iter().zip(&dynamic.points) {
        let omega = entry.frequency;
        let lorentzian = gap * gap / (gap * gap + omega * omega);
        let scaled = Polarisation {
            points: entries[0]
                .polarisation
                .points
                .iter()
                .map(|point| {
                    let mut point = point.clone();
                    let size = point.vectors.len();
                    for column in 0..size {
                        for row in 0..size {
                            point.matrix.set(
                                row,
                                column,
                                point.matrix.get(row, column).scale(lorentzian),
                            );
                        }
                    }
                    point
                })
                .collect(),
            ..entries[0].polarisation.clone()
        };
        for (a, b) in entry.polarisation.points.iter().zip(&scaled.points) {
            let (worst, largest) = common::deviation(&a.matrix, &b.matrix);
            assert!(worst <= 1e-14 * largest, "{omega}: {worst:e}");
        }
        let reference = crpa::screen(
            &ctx,
            &bloch,
            &wannier,
            &scaled,
            &controls(Screening::Full, &[]).interactions,
        )
        .unwrap();
        let (u, expected) = (
            point.interactions.density[0],
            reference.interactions.density[0],
        );
        assert!((u - expected).abs() < 1e-13, "{omega}: {u} {expected}");
        println!(
            "flat bands, Δ = {gap:.4} Ha: U(i{omega}) = {u:.10} Ha (scaled static {expected:.10})"
        );
    }
}

fn print_table(dynamic: &Dynamic) {
    for point in &dynamic.points {
        println!(
            "   ω = {:>8} Ha: U = {:?}",
            point.frequency,
            point
                .interactions
                .density
                .iter()
                .step_by(3)
                .map(|u| format!("{u:.8}"))
                .collect::<Vec<_>>()
        );
    }
    println!(
        "   bare U = {:?}; remaining at the last frequency {:?}; ω²(U_bare − U) {:?}, change {:?}; largest fall {:.1e}; imaginary {:.1e}",
        dynamic.bare.density.iter().step_by(3).collect::<Vec<_>>(),
        dynamic.analytic.remaining,
        dynamic.analytic.tail,
        dynamic.analytic.tail_change,
        dynamic.analytic.largest_fall,
        dynamic.analytic.imaginary
    );
}

#[test]
fn u_rises_monotonically_to_the_bare_value_along_the_imaginary_axis() {
    let ctx = Ctx::new();
    let case = case(&ctx);
    let frequencies = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1e3, 1e4];
    let dynamic = frequency::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &controls(Screening::Constrained, &frequencies),
    )
    .unwrap();
    print_table(&dynamic);
    let bare = &dynamic.bare;
    let count = bare.wannier;
    assert!(dynamic.analytic.imaginary < 1e-14);
    assert!(dynamic.analytic.odd < 1e-12);
    // Monotone: no on-site element falls between neighbouring frequencies,
    // and every one stays below the bare value.
    assert!(dynamic.analytic.largest_fall < 0.0);
    for pair in dynamic.points.windows(2) {
        for i in 0..count {
            let (a, b) = (
                pair[0].interactions.density[i * count + i],
                pair[1].interactions.density[i * count + i],
            );
            assert!(a < b && b < bare.density[i * count + i], "{a} {b}");
            for j in 0..count {
                let (a, b) = (
                    pair[0].interactions.exchange[i * count + j],
                    pair[1].interactions.exchange[i * count + j],
                );
                assert!(a <= b + 1e-15 && b <= bare.exchange[i * count + j] + 1e-15);
            }
        }
    }
    // The approach to the bare value is the ω⁻² tail: at 1e4 Ha what remains
    // is c/ω² with c steady to a part in 1e4 from 1e3 Ha.
    let effect: Vec<f64> = (0..count)
        .map(|i| {
            bare.density[i * count + i] - dynamic.points[0].interactions.density[i * count + i]
        })
        .collect();
    for i in 0..count {
        let remaining = dynamic.analytic.remaining[i];
        assert!(
            remaining > 0.0 && remaining < 1e-6 * effect[i],
            "{remaining:e}"
        );
        assert!(dynamic.analytic.tail[i] > 0.0);
    }
    let change = dynamic.analytic.tail_change.unwrap();
    assert!(change < 1e-4, "{change:e}");
    // Inter-site and off-diagonal elements approach the bare ones too.
    let last = &dynamic.points.last().unwrap().interactions;
    for (a, b) in last.density.iter().zip(&bare.density) {
        assert!((a - b).abs() < 1e-6 * effect[0]);
    }
    for (shell, reference) in last.intersite.iter().zip(&bare.intersite) {
        for (a, b) in shell.values.iter().zip(&reference.values) {
            assert!((a - b).abs() < 1e-6 * effect[0]);
        }
    }
    assert!(!dynamic.warnings.iter().any(|w| w.contains("ω⁻² regime")));
    // A grid that stops short of the tail says so.
    let short = frequency::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &controls(Screening::Constrained, &[0.1, 0.3]),
    )
    .unwrap();
    assert!(short.analytic.tail_change.unwrap() > frequency::TAIL_FRACTION);
    assert!(short.warnings.iter().any(|w| w.contains("ω⁻² regime")));
}

#[test]
fn a_metal_screens_dynamically_without_its_fermi_surface_term() {
    let ctx = Ctx::new();
    // One band of width 0.4 Ha along x, half filled with Fermi–Dirac
    // occupations, two empty bands above; real hoppings, centred plane
    // waves on an odd mesh: time-reversal symmetric.
    let mut model = real_five([5, 1, 1]);
    model.orbitals.truncate(2);
    model.hoppings = vec![
        (
            [0, 0, 0],
            vec![
                Complex::real(-0.2),
                Complex::real(0.04),
                Complex::real(0.04),
                Complex::real(0.9),
            ],
        ),
        (
            [1, 0, 0],
            vec![
                Complex::real(0.1),
                Complex::real(0.02),
                Complex::real(0.01),
                Complex::real(0.03),
            ],
        ),
        (
            [-1, 0, 0],
            vec![
                Complex::real(0.1),
                Complex::real(0.01),
                Complex::real(0.02),
                Complex::real(0.03),
            ],
        ),
    ];
    let built = model.build_centred(&ctx);
    let (mu, width) = (-0.2, 0.05);
    let bloch = common::occupied(&ctx, &built.bloch, |k, n| {
        common::fermi(built.bloch.eigenvalues(k)[n], mu, width)
    })
    .with_smearing(
        qemicore_wannier::bloch::Smearing::new(
            qemicore_pw::occupations::Occupations::FermiDirac { width },
            mu,
        )
        .unwrap(),
    )
    .unwrap();
    let wannier = localised(&ctx, &bloch, 0..1);
    let dynamic = frequency::run(
        &ctx,
        &bloch,
        &wannier,
        &frequency::Controls {
            bands: 2,
            ..controls(Screening::Full, &[0.0, 0.02, 0.5, 50.0])
        },
    )
    .unwrap();
    print_table(&dynamic);
    assert!(dynamic.warnings.iter().any(|w| w == crpa::METAL_WARNING));
    assert!(dynamic.analytic.odd < 1e-12 && dynamic.analytic.largest_fall < 0.0);
    // The static point holds the Fermi-surface term, the others do not; the
    // double sum agrees at every frequency.
    let entries = polarisation::imaginary(
        &ctx,
        &bloch,
        &polarisation::Controls {
            bands: 2,
            cutoff: CUTOFF,
            target: Vec::new(),
            elements: Elements::Automatic,
        },
        &[0.0, 0.02, 0.5],
    )
    .unwrap();
    for entry in &entries {
        for (q, point) in entry.polarisation.points.iter().enumerate() {
            let dense = common::dense_response(
                &bloch,
                2,
                &[],
                q,
                &point.vectors,
                entry.frequency,
                Some((mu, width)),
            );
            let (even, _) = common::split_hermitian(&dense);
            let (worst, largest) = common::deviation(&point.matrix, &even);
            assert!(worst <= 1e-12 * largest, "{}: {worst:e}", entry.frequency);
        }
    }
    let head = |index: usize| entries[index].polarisation.points[0].matrix.get(0, 0).re;
    assert!(head(0) < -1e-3);
    assert!(head(1).abs() < 1e-12 && head(2).abs() < 1e-12);
}

#[test]
fn states_without_time_reversal_symmetry_are_refused_at_finite_frequency() {
    let ctx = Ctx::new();
    let built = common::five([3, 3, 1], 1).build(&ctx);
    let bloch = insulating(&ctx, &built, 2);
    let wannier = localised(&ctx, &bloch, 1..3);
    let refused = frequency::run(
        &ctx,
        &bloch,
        &wannier,
        &controls(Screening::Constrained, &[0.0, 0.5]),
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("without time-reversal symmetry")),
        "{refused:?}"
    );
    let entries = polarisation::imaginary(&ctx, &bloch, &sum(&[1, 2]), &[0.0, 0.5]).unwrap();
    assert!(
        entries[1].odd > frequency::ODD_TOLERANCE,
        "{}",
        entries[1].odd
    );
    // The static point alone has no odd part and is accepted.
    let alone = frequency::run(
        &ctx,
        &bloch,
        &wannier,
        &controls(Screening::Constrained, &[0.0]),
    )
    .unwrap();
    let p = polarisation::run(&ctx, &bloch, &sum(&[1, 2])).unwrap();
    let reference = crpa::screen(
        &ctx,
        &bloch,
        &wannier,
        &p,
        &controls(Screening::Constrained, &[0.0]).interactions,
    )
    .unwrap();
    same_numbers(&alone.points[0].interactions, &reference.interactions);
    assert!(alone.analytic.tail_change.is_none());
}

#[test]
fn malformed_requests_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let case = case(&ctx);
    let invalid = |error: QError, name: &str| matches!(&error, QError::InvalidInput { field, .. } if field == name);
    let many: Vec<f64> = (0..65).map(f64::from).collect();
    for frequencies in [
        vec![],
        vec![-0.1],
        vec![f64::NAN],
        vec![0.0, f64::INFINITY],
        vec![1.0, 0.5],
        vec![0.5, 0.5],
        many,
    ] {
        let error = frequency::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, &frequencies),
        )
        .unwrap_err();
        assert!(
            invalid(error, "wannier.polarisation.frequencies"),
            "{frequencies:?}"
        );
        assert!(invalid(
            polarisation::imaginary(&ctx, &case.bloch, &sum(&[]), &frequencies).unwrap_err(),
            "wannier.polarisation.frequencies"
        ));
    }
    for bands in [0, 6] {
        let error = frequency::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &frequency::Controls {
                bands,
                ..controls(Screening::Constrained, &[0.0])
            },
        )
        .unwrap_err();
        assert!(invalid(error, "wannier.frequency.bands"));
    }
    // Target bands beyond the band count.
    let error = frequency::run(
        &ctx,
        &case.bloch,
        &case.mixed,
        &frequency::Controls {
            bands: 2,
            ..controls(Screening::Constrained, &[0.0])
        },
    )
    .unwrap_err();
    assert!(invalid(error, "wannier.frequency.bands"));
    // A gauge of another Bloch set.
    let mut foreign = case.mixed.clone();
    foreign.gauge.pop();
    assert!(invalid(
        frequency::run(
            &ctx,
            &case.bloch,
            &foreign,
            &controls(Screening::Constrained, &[0.0])
        )
        .unwrap_err(),
        "wannier.gauge"
    ));
    let starved = Ctx::new().with_memory_limit(512);
    assert!(matches!(
        frequency::run(
            &starved,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, &[0.0, 1.0])
        )
        .unwrap_err(),
        QError::MemoryExceeded { .. }
    ));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        frequency::run(
            &cancelled,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, &[0.0, 1.0])
        )
        .unwrap_err(),
        QError::Cancelled { .. }
    ));
    assert!(matches!(
        polarisation::imaginary(&cancelled, &case.bloch, &sum(&[]), &[0.0, 1.0]).unwrap_err(),
        QError::Cancelled { .. }
    ));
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
    let case = case(&ctx);
    let bits = || -> Vec<u64> {
        let ctx = Ctx::new();
        let dynamic = frequency::run(
            &ctx,
            &case.bloch,
            &case.mixed,
            &controls(Screening::Constrained, &[0.0, 0.7]),
        )
        .unwrap();
        let mut out: Vec<u64> = Vec::new();
        for point in &dynamic.points {
            let v = &point.interactions;
            out.extend(v.density.iter().chain(&v.exchange).map(|x| x.to_bits()));
            out.push(point.odd.to_bits());
        }
        let entries = polarisation::imaginary(&ctx, &case.bloch, &sum(&[1, 2]), &[0.7]).unwrap();
        for point in &entries[0].polarisation.points {
            out.extend(
                point
                    .matrix
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
            );
        }
        out
    };
    let reference = pool(1).install(bits);
    assert!(reference.len() > 1000);
    for threads in [2, 8] {
        assert_eq!(pool(threads).install(bits), reference);
    }
}

#[test]
fn a_band_count_that_splits_a_degenerate_multiplet_is_refused() {
    let ctx = Ctx::new();
    let case = case(&ctx);
    // The same states with bands 3 and 4 made degenerate at k and −k (the
    // states themselves are untouched: only the energies are read).
    let points = case.bloch.kpoints();
    let bloch = Bloch::new(
        &ctx,
        *case.bloch.lattice(),
        case.bloch.mesh(),
        case.bloch.grid(),
        (0..points)
            .map(|k| {
                let mut energies = case.bloch.eigenvalues(k).to_vec();
                // Mesh point 4 is (1/3, 1/3, 0) and 8 its partner −k.
                if k == 4 || k == 8 {
                    energies[4] = energies[3];
                }
                energies
            })
            .collect(),
        (0..points)
            .map(|k| case.bloch.occupations(k).to_vec())
            .collect(),
        (0..points).map(|k| case.bloch.modes(k).to_vec()).collect(),
        (0..points)
            .map(|k| {
                (0..5)
                    .map(|n| case.bloch.coefficients(k, n).to_vec())
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    let refused = frequency::run(
        &ctx,
        &bloch,
        &case.mixed,
        &frequency::Controls {
            bands: 4,
            ..controls(Screening::Constrained, &[0.0, 1.0])
        },
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.contains("splits a degenerate multiplet") && what.contains("mesh point 4")),
        "{refused:?}"
    );
    // Five bands split nothing.
    frequency::run(
        &ctx,
        &bloch,
        &case.mixed,
        &controls(Screening::Constrained, &[0.0, 1.0]),
    )
    .unwrap();
}
