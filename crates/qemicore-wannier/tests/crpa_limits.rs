//! Static constrained RPA against its limits and an independent dense route.
//!
//! The reference is written here from the definitions: the polarisation by
//! the double sum over all ordered pairs of states with plane-wave
//! coefficients summed directly, `W = (1 − vP)⁻¹ v` by unsymmetrised Gaussian
//! elimination, and the contraction with the Fourier components of the
//! Wannier densities. It shares no transform of state products, no
//! forward/reverse identity, no symmetrisation and no Cholesky factor with
//! the crate.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use std::sync::OnceLock;

use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::{complex::Complex, hermitian};
use qemicore_wannier::{
    CMatrix,
    bloch::Bloch,
    crpa::{self, Screening},
    interactions::{self, Interactions, Kernel, Kind},
    interpolate,
    mlwf::{self, Wannier},
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
    polarisation::{self, Elements, Polarisation},
    realspace,
};

const MESH: [usize; 3] = [3, 3, 3];
const BANDS: usize = 5;
const CUTOFF: f64 = 1.5;
const CENTRES: [([f64; 3], f64); 5] = [
    ([0.0, 0.0, 0.0], 0.8),
    ([0.5, 0.0, 0.0], 0.7),
    ([0.0, 0.5, 0.0], 0.9),
    ([0.0, 0.0, 0.5], 0.75),
    ([0.5, 0.5, 0.5], 0.85),
];

struct Case {
    bloch: Bloch,
    /// Functions of bands 1 and 2: one full, one empty.
    mixed: Wannier,
    /// Functions of bands 0 and 1: both full.
    filled: Wannier,
    /// Functions of all five bands.
    all: Wannier,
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

fn case() -> &'static Case {
    static CASE: OnceLock<Case> = OnceLock::new();
    CASE.get_or_init(|| {
        let ctx = Ctx::new();
        let built = common::five(MESH, 1).build(&ctx);
        let bloch = common::occupied(&ctx, &built.bloch, |_, band| f64::from(u8::from(band < 2)));
        Case {
            mixed: localised(&ctx, &bloch, 1..3),
            filled: localised(&ctx, &bloch, 0..2),
            all: localised(&ctx, &bloch, 0..5),
            bloch,
        }
    })
}

fn controls(screening: Screening) -> crpa::Controls {
    crpa::Controls {
        screening,
        bands: BANDS,
        cutoff: CUTOFF,
        band_step: 1,
        cutoff_step: 0.3,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: true,
        },
    }
}

/// `ρ̃(Q) = ∫ w_i* w_j exp(−iQ·r)` on the supercell grid.
fn components(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    kernel: &Kernel,
    i: usize,
    j: usize,
) -> Vec<Complex> {
    let left = realspace::wannier_function(ctx, bloch, &wannier.gauge, i).unwrap();
    let right = realspace::wannier_function(ctx, bloch, &wannier.gauge, j).unwrap();
    let product: Vec<Complex> = left
        .values
        .iter()
        .zip(&right.values)
        .map(|(a, b)| a.conj() * *b)
        .collect();
    kernel.transform(ctx, &product).unwrap()
}

/// What the dense route removes from the polarisation.
enum Removal<'a> {
    /// The transitions inside a band group.
    Target(&'a [usize]),
    /// The share `p p'` of every transition, by the weights in a subspace.
    Weights(&'a [Vec<f64>]),
}

/// `W − v` at every mesh point by the dense route, in the basis the crate
/// lists (the basis is checked against an independent count elsewhere).
fn dense_differences(
    bloch: &Bloch,
    basis: &Polarisation,
    bands: usize,
    removal: &Removal<'_>,
) -> Vec<CMatrix> {
    basis
        .points
        .iter()
        .enumerate()
        .map(|(q, point)| {
            let p = match removal {
                Removal::Target(target) => {
                    common::dense_polarisation(bloch, bands, target, q, &point.vectors)
                }
                Removal::Weights(weights) => {
                    common::dense_projected_polarisation(bloch, bands, weights, q, &point.vectors)
                }
            };
            let (mut w, v) = common::dense_screened(bloch, q, &point.vectors, &p);
            for (i, bare) in v.iter().enumerate() {
                w.set(i, i, w.get(i, i) - Complex::real(*bare));
            }
            w
        })
        .collect()
}

/// `(1/Ω_sc) Σ_q exp(−iq·R) Σ_{GG'} ρ̃_a(q+G)* [W − v]_{GG'}(q) ρ̃_b(q+G')`.
fn contract(
    bloch: &Bloch,
    basis: &Polarisation,
    differences: &[CMatrix],
    a: &[Complex],
    b: &[Complex],
    shift: [i32; 3],
) -> Complex {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let dims: [i64; 3] = std::array::from_fn(|x| (mesh[x] * grid[x]) as i64);
    let mut total = Complex::ZERO;
    for (q, point) in basis.points.iter().enumerate() {
        let c = [
            q / (mesh[1] * mesh[2]),
            (q / mesh[2]) % mesh[1],
            q % mesh[2],
        ];
        let indices: Vec<usize> = point
            .vectors
            .iter()
            .map(|g| {
                let mut index = 0;
                for x in 0..3 {
                    let frequency = c[x] as i64 + mesh[x] as i64 * i64::from(g[x]);
                    index = index * dims[x] + frequency.rem_euclid(dims[x]);
                }
                index as usize
            })
            .collect();
        let mut term = Complex::ZERO;
        for (i, &left) in indices.iter().enumerate() {
            for (j, &right) in indices.iter().enumerate() {
                term += a[left].conj() * differences[q].get(i, j) * b[right];
            }
        }
        let angle = std::f64::consts::TAU
            * (0..3)
                .map(|x| c[x] as f64 * f64::from(shift[x]) / mesh[x] as f64)
                .sum::<f64>();
        total += term * Complex::new(angle.cos(), -angle.sin());
    }
    total.scale(1.0 / (bloch.cell().volume() * bloch.kpoints() as f64))
}

fn onsite(v: &Interactions) -> Vec<f64> {
    (0..v.wannier)
        .map(|i| v.density[i * v.wannier + i])
        .collect()
}

/// Every element of `screened` against bare plus the dense correction.
fn compare(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    screened: &crpa::Screened,
    removal: &Removal<'_>,
) -> f64 {
    let basis = polarisation::run(
        ctx,
        bloch,
        &polarisation::Controls {
            bands: BANDS,
            cutoff: CUTOFF,
            target: Vec::new(),
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    let differences = dense_differences(bloch, &basis, BANDS, removal);
    let kernel = Kernel::new(ctx, &common::cubic(15.0), [24; 3]).unwrap();
    let count = screened.bare.wannier;
    let densities: Vec<Vec<Complex>> = (0..count)
        .map(|i| components(ctx, bloch, wannier, &kernel, i, i))
        .collect();
    let (v, bare) = (&screened.interactions, &screened.bare);
    let mut worst: f64 = 0.0;
    let mut largest_correction: f64 = 0.0;
    for i in 0..count {
        for j in 0..count {
            let correction = contract(
                bloch,
                &basis,
                &differences,
                &densities[i],
                &densities[j],
                [0; 3],
            );
            assert!(correction.im.abs() < 1e-12);
            largest_correction = largest_correction.max(correction.re.abs());
            worst = worst.max(
                (v.density[i * count + j] - bare.density[i * count + j] - correction.re).abs(),
            );
            if i != j {
                let pair = components(ctx, bloch, wannier, &kernel, i, j);
                let correction = contract(bloch, &basis, &differences, &pair, &pair, [0; 3]);
                worst = worst.max(
                    (v.exchange[i * count + j] - bare.exchange[i * count + j] - correction.re)
                        .abs(),
                );
            }
        }
    }
    assert_eq!(v.intersite.len(), 6);
    for (shell, bare_shell) in v.intersite.iter().zip(&bare.intersite) {
        assert_eq!(shell.vector, bare_shell.vector);
        for i in 0..count {
            for j in 0..count {
                let correction = contract(
                    bloch,
                    &basis,
                    &differences,
                    &densities[i],
                    &densities[j],
                    shell.vector,
                );
                worst = worst.max(
                    (shell.values[i * count + j]
                        - bare_shell.values[i * count + j]
                        - correction.re)
                        .abs(),
                );
            }
        }
    }
    // The corrections compared are not zeros.
    assert!(largest_correction > 1e-3, "{largest_correction:e}");
    worst
}

#[test]
fn without_a_polarisation_the_screened_interaction_is_the_bare_one() {
    let ctx = Ctx::new();
    let case = case();
    let settings = interactions::Controls {
        shells: 1,
        exchange: true,
    };
    let bare = interactions::run(&ctx, &case.bloch, &case.mixed, &settings).unwrap();
    assert_eq!(bare.kind, Kind::Bare);
    assert!(bare.screening.is_none());
    // Every computed band in the target: every transition is removed, the
    // constrained polarisation vanishes, and the result is the bare one —
    // not to a tolerance, to the bit.
    let nothing = polarisation::run(
        &ctx,
        &case.bloch,
        &polarisation::Controls {
            bands: BANDS,
            cutoff: CUTOFF,
            target: (0..BANDS).collect(),
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    assert_eq!(nothing.kept, 0);
    assert!(nothing.removed > 0);
    for wannier in [&case.mixed, &case.all] {
        let unscreened = crpa::screen(&ctx, &case.bloch, wannier, &nothing, &settings).unwrap();
        let reference = interactions::run(&ctx, &case.bloch, wannier, &settings).unwrap();
        assert_eq!(unscreened.bare, reference);
        let v = &unscreened.interactions;
        assert_eq!(v.density, reference.density);
        assert_eq!(v.exchange, reference.exchange);
        assert_eq!(v.intersite, reference.intersite);
        let record = v.screening.as_ref().unwrap();
        assert_eq!(record.smallest_pivot, 1.0);
        assert_eq!(record.head.unwrap().inverse_dielectric, 1.0);
        assert_eq!(record.head.unwrap().excess, 0.0);
    }
    // A polarisation that is zero because it was switched off by hand.
    let mut off = polarisation::run(
        &ctx,
        &case.bloch,
        &polarisation::Controls {
            bands: BANDS,
            cutoff: CUTOFF,
            target: Vec::new(),
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    for point in &mut off.points {
        let size = point.vectors.len();
        point.matrix = CMatrix::zeros(size, size);
    }
    let unscreened = crpa::screen(&ctx, &case.bloch, &case.mixed, &off, &settings).unwrap();
    assert_eq!(unscreened.interactions.density, bare.density);
    assert_eq!(unscreened.interactions.kind, Kind::RpaStatic);
    // The method itself refuses the case where nothing would screen: all
    // five bands are the target of the five functions.
    let refused = crpa::run(
        &ctx,
        &case.bloch,
        &case.all,
        &controls(Screening::Constrained),
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::InvalidInput { field, .. } if field.starts_with("wannier.crpa")),
        "{refused:?}"
    );
}

#[test]
fn rpa_and_constrained_rpa_equal_the_dense_route_and_obey_their_orderings() {
    let ctx = Ctx::new();
    let case = case();
    let (bloch, wannier) = (&case.bloch, &case.mixed);
    let rpa = crpa::run(&ctx, bloch, wannier, &controls(Screening::Full)).unwrap();
    let constrained = crpa::run(&ctx, bloch, wannier, &controls(Screening::Constrained)).unwrap();
    assert_eq!(rpa.interactions.kind, Kind::RpaStatic);
    assert_eq!(constrained.interactions.kind, Kind::CrpaStatic);
    assert_eq!(rpa.bare, constrained.bare);
    let record = constrained.interactions.screening.as_ref().unwrap();
    assert_eq!(record.target, vec![1, 2]);
    assert_eq!(
        (record.bands, record.cutoff, record.mesh),
        (BANDS, CUTOFF, MESH)
    );
    // 27 × 27 pairs of mesh points: band 1 → band 2 removed, the other five
    // of the six occupied-to-empty band pairs kept.
    assert_eq!(record.removed_transitions, 729);
    assert_eq!(record.kept_transitions, 729 * 5);
    assert!(!record.equals_rpa);
    let full = rpa.interactions.screening.as_ref().unwrap();
    assert!(full.target.is_empty() && full.equals_rpa);
    assert_eq!(full.kept_transitions, 729 * 6);

    // The independent dense route, element by element.
    let rpa_error = compare(&ctx, bloch, wannier, &rpa, &Removal::Target(&[]));
    let constrained_error = compare(
        &ctx,
        bloch,
        wannier,
        &constrained,
        &Removal::Target(&[1, 2]),
    );
    println!(
        "screened elements against the dense route: RPA {rpa_error:.2e} Ha, constrained {constrained_error:.2e} Ha"
    );
    assert!(rpa_error < 1e-10 && constrained_error < 1e-10);

    // 0 < U_RPA ≤ U_cRPA ≤ U_bare on site, strictly here; the same for the
    // exchange elements, which are quadratic forms too.
    let (bare, u_c, u_r) = (
        onsite(&constrained.bare),
        onsite(&constrained.interactions),
        onsite(&rpa.interactions),
    );
    for i in 0..2 {
        assert!(
            0.0 < u_r[i] && u_r[i] < u_c[i] && u_c[i] < bare[i],
            "{u_r:?} {u_c:?} {bare:?}"
        );
        assert!(bare[i] - u_c[i] > 1e-3 && u_c[i] - u_r[i] > 1e-4);
    }
    let (j_bare, j_c, j_r) = (
        constrained.bare.exchange[1],
        constrained.interactions.exchange[1],
        rpa.interactions.exchange[1],
    );
    assert!(0.0 <= j_r && j_r <= j_c && j_c <= j_bare);
    println!(
        "model, functions of bands 1 and 2: U bare {:.6}, cRPA {:.6}, RPA {:.6} Ha; J bare {j_bare:.6}, cRPA {j_c:.6}, RPA {j_r:.6} Ha",
        bare[0], u_c[0], u_r[0]
    );

    // W_r(q) is Hermitian and positive semidefinite, its inverse dielectric
    // matrix inverts the matrix built here, and the dielectric function is
    // the head of the unsymmetrised inverse.
    let p = polarisation::run(
        &ctx,
        bloch,
        &polarisation::Controls {
            bands: BANDS,
            cutoff: CUTOFF,
            target: vec![1, 2],
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    for q in [0, 1, 5, 13, 26] {
        let point = &p.points[q];
        let size = point.vectors.len();
        let w = crpa::screened_interaction(&ctx, point).unwrap();
        for i in 0..size {
            assert_eq!(w.get(i, i).im, 0.0);
            for j in 0..i {
                assert_eq!(w.get(i, j), w.get(j, i).conj());
            }
        }
        let (values, _) = hermitian::eigh(&ctx, &w).unwrap();
        assert!(values.iter().all(|x| *x >= -1e-12), "{values:?}");
        let reference = common::dense_polarisation(bloch, BANDS, &[1, 2], q, &point.vectors);
        let (dense, v) = common::dense_screened(bloch, q, &point.vectors, &reference);
        let mut worst: f64 = 0.0;
        for i in 0..size {
            for j in 0..size {
                worst = worst.max((w.get(i, j) - dense.get(i, j)).abs());
            }
        }
        assert!(worst < 1e-11, "mesh point {q}: {worst:e}");
        // ε̃ ε̃⁻¹ = 1 with ε̃ = 1 − v^{1/2} P v^{1/2} built here.
        let inverse = crpa::inverse_dielectric(&ctx, point).unwrap();
        let mut epsilon = CMatrix::identity(size);
        for i in 0..size {
            for j in 0..size {
                let screened = reference.get(i, j).scale((v[i] * v[j]).sqrt());
                epsilon.set(i, j, epsilon.get(i, j) - screened);
            }
        }
        for i in 0..size {
            for j in 0..size {
                let mut product = Complex::ZERO;
                for l in 0..size {
                    product += epsilon.get(i, l) * inverse.get(l, j);
                }
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                assert!((product - expected).abs() < 1e-12);
            }
        }
        if q == 0 {
            // The limit q → 0 is not computed, and says so.
            assert!(matches!(
                crpa::dielectric_function(&ctx, point).unwrap_err(),
                QError::Unsupported { .. }
            ));
            // The Q = 0 row of W is the Madelung term's, not this matrix's.
            assert!((0..size).all(|i| w.get(0, i) == Complex::ZERO));
        } else {
            let mut unsymmetrised = CMatrix::identity(size);
            for i in 0..size {
                for j in 0..size {
                    unsymmetrised.set(
                        i,
                        j,
                        unsymmetrised.get(i, j) - reference.get(i, j).scale(v[i]),
                    );
                }
            }
            let head = common::solve(&unsymmetrised, &CMatrix::identity(size)).get(0, 0);
            let function = crpa::dielectric_function(&ctx, point).unwrap();
            assert!((function - 1.0 / head.re).abs() < 1e-12 && function > 1.0);
        }
    }
    // The head record: the mean of [ε̃⁻¹]₀₀ over the six shortest wavevectors
    // of the cubic mesh, and ξ(1 − mean).
    let head = record.head.unwrap();
    assert_eq!(head.points, 6);
    assert!((head.wavevector - std::f64::consts::TAU / 15.0).abs() < 1e-12);
    let mut mean = 0.0;
    for q in [1, 2, 3, 6, 9, 18] {
        mean += 1.0 / crpa::dielectric_function(&ctx, &p.points[q]).unwrap() / 6.0;
    }
    assert!((head.inverse_dielectric - mean).abs() < 1e-13);
    assert!(head.range.0 <= mean && mean <= head.range.1 && head.range.1 < 1.0);
    assert!((head.excess - constrained.bare.madelung * (1.0 - mean)).abs() < 1e-14);
    assert!(record.smallest_pivot >= 1.0 - 1e-12 && record.largest_matrix == p.largest());
}

#[test]
fn a_completely_filled_target_makes_constrained_rpa_the_rpa() {
    let ctx = Ctx::new();
    let case = case();
    let rpa = crpa::run(&ctx, &case.bloch, &case.filled, &controls(Screening::Full)).unwrap();
    let constrained = crpa::run(
        &ctx,
        &case.bloch,
        &case.filled,
        &controls(Screening::Constrained),
    )
    .unwrap();
    let record = constrained.interactions.screening.as_ref().unwrap();
    // Bands 0 and 1 are full: no transition lies inside the target.
    assert_eq!(record.target, vec![0, 1]);
    assert_eq!(record.removed_transitions, 0);
    assert!(record.equals_rpa);
    assert_eq!(constrained.interactions.kind, Kind::CrpaStatic);
    assert_eq!(constrained.interactions.density, rpa.interactions.density);
    assert_eq!(constrained.interactions.exchange, rpa.interactions.exchange);
    assert_eq!(
        constrained.interactions.intersite,
        rpa.interactions.intersite
    );
    let (bare, screened) = (onsite(&rpa.bare), onsite(&rpa.interactions));
    assert!(screened[0] < bare[0] && screened[1] < bare[1]);
}

#[test]
fn the_convergence_sequences_are_measured_and_become_typed_terms_of_the_model() {
    let ctx = Ctx::new();
    let case = case();
    let (bloch, wannier) = (&case.bloch, &case.mixed);
    let settings = controls(Screening::Constrained);
    let screened = crpa::run(&ctx, bloch, wannier, &settings).unwrap();
    let v = &screened.interactions;
    let record = v.screening.as_ref().unwrap();
    let (u, bare) = (onsite(v), onsite(&screened.bare));
    assert_eq!(record.bare_onsite, bare);
    // Each rung is what a calculation at that setting alone returns.
    let alone = |bands: usize, cutoff: f64| -> Vec<f64> {
        let p = polarisation::run(
            &ctx,
            bloch,
            &polarisation::Controls {
                bands,
                cutoff,
                target: vec![1, 2],
                elements: Elements::Automatic,
            },
        )
        .unwrap();
        onsite(
            &crpa::screen(&ctx, bloch, wannier, &p, &settings.interactions)
                .unwrap()
                .interactions,
        )
    };
    let bands: Vec<usize> = record.band_sequence.iter().map(|rung| rung.bands).collect();
    let cutoffs: Vec<f64> = record
        .cutoff_sequence
        .iter()
        .map(|rung| rung.cutoff)
        .collect();
    assert_eq!(bands, vec![3, 4, 5]);
    assert!(
        cutoffs
            .iter()
            .zip([0.9, 1.2, 1.5])
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    for rung in record.band_sequence.iter().chain(&record.cutoff_sequence) {
        let reference = alone(rung.bands, rung.cutoff);
        for (a, b) in rung.onsite.iter().zip(&reference) {
            assert!(
                (a - b).abs() < 1e-13,
                "{} bands, {} Ha: {a} vs {b}",
                rung.bands,
                rung.cutoff
            );
        }
    }
    assert_eq!(record.band_sequence[2].onsite, u);
    assert_eq!(record.cutoff_sequence[2].onsite, u);
    assert!(record.cutoff_sequence[0].largest_matrix < record.cutoff_sequence[2].largest_matrix);
    // More bands and more plane waves screen more: both sequences fall.
    for sequence in [&record.band_sequence, &record.cutoff_sequence] {
        for i in 0..2 {
            assert!(
                sequence[0].onsite[i] >= sequence[1].onsite[i]
                    && sequence[1].onsite[i] >= sequence[2].onsite[i]
            );
        }
    }
    println!(
        "model cRPA sequences of U (function 0), Ha: bands 3/4/5: {:.6} {:.6} {:.6}; cutoff 0.9/1.2/1.5 Ha: {:.6} {:.6} {:.6}; bare {:.6}; warnings: {:?}",
        record.band_sequence[0].onsite[0],
        record.band_sequence[1].onsite[0],
        record.band_sequence[2].onsite[0],
        record.cutoff_sequence[0].onsite[0],
        record.cutoff_sequence[1].onsite[0],
        record.cutoff_sequence[2].onsite[0],
        bare[0],
        record.warnings
    );

    // The model carries the screened interaction and its measured terms.
    let tb = interpolate::run(&ctx, bloch, wannier).unwrap();
    let subspace = Subspace::Isolated(1..3);
    let inputs = Inputs {
        bloch,
        wannier,
        tight_binding: &tb,
        interactions: Some(v),
        subspace: &subspace,
        reference: None,
        coarser: None,
    };
    let downfolded = model::run(&ctx, &inputs).unwrap();
    assert_eq!(
        downfolded.interactions.as_ref().unwrap().kind,
        Kind::CrpaStatic
    );
    assert_eq!(downfolded.hubbard.u.as_ref().unwrap(), &u);
    assert_eq!(downfolded.warnings, record.warnings);
    let effect = downfolded.error("screening.effect").unwrap();
    let expected = (bare[0] - u[0]).max(bare[1] - u[1]);
    assert_eq!(
        (effect.basis, effect.value),
        (Basis::Measured, Some(expected))
    );
    let last = |sequence: &[interactions::Rung]| -> f64 {
        (0..2)
            .map(|i| (sequence[2].onsite[i] - sequence[1].onsite[i]).abs())
            .fold(0.0, f64::max)
    };
    let by_bands = downfolded.error("screening.bands").unwrap();
    assert_eq!(
        (by_bands.basis, by_bands.value),
        (Basis::Measured, Some(last(&record.band_sequence)))
    );
    let by_cutoff = downfolded.error("screening.cutoff").unwrap();
    assert_eq!(
        (by_cutoff.basis, by_cutoff.value),
        (Basis::Measured, Some(last(&record.cutoff_sequence)))
    );
    assert!(by_bands.value.unwrap() > 0.0 && by_cutoff.value.unwrap() > 0.0);
    let head = downfolded.error("screening.head").unwrap();
    assert_eq!(
        (head.basis, head.value),
        (Basis::Heuristic, Some(record.head.unwrap().excess))
    );
    let uncovered = downfolded.error("screening.model").unwrap();
    assert!(uncovered.value.is_none() && uncovered.basis == Basis::Heuristic);
    assert!(uncovered.detail.contains("frequency dependence"));

    // An interaction screened at one setting has no sequence: the terms say
    // so instead of carrying a number, and the result carries a warning.
    let p = polarisation::run(
        &ctx,
        bloch,
        &polarisation::Controls {
            bands: BANDS,
            cutoff: CUTOFF,
            target: vec![1, 2],
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    let single = crpa::screen(&ctx, bloch, wannier, &p, &settings.interactions).unwrap();
    assert_eq!(single.interactions.density, v.density);
    let unmeasured = model::run(
        &ctx,
        &Inputs {
            interactions: Some(&single.interactions),
            ..inputs
        },
    )
    .unwrap();
    for name in ["screening.bands", "screening.cutoff"] {
        let term = unmeasured.error(name).unwrap();
        assert!(term.value.is_none() && term.basis == Basis::Heuristic);
    }
    assert!(
        unmeasured
            .warnings
            .iter()
            .any(|w| w.contains("no convergence sequence"))
    );
    assert_eq!(
        unmeasured.error("screening.effect").unwrap().value,
        Some(expected)
    );
    // A bare interaction cannot measure the mesh convergence of a screened one.
    let mismatched = model::run(
        &ctx,
        &Inputs {
            coarser: Some(&screened.bare),
            ..inputs
        },
    )
    .unwrap_err();
    assert!(matches!(mismatched, QError::InvalidInput { .. }));
    // The bare model is as before: no screening numbers, no warnings.
    let plain = model::run(
        &ctx,
        &Inputs {
            interactions: Some(&screened.bare),
            ..inputs
        },
    )
    .unwrap();
    assert!(plain.warnings.is_empty() && plain.error("screening.effect").is_none());
    assert!(
        plain
            .error("screening.model")
            .unwrap()
            .detail
            .contains("bare")
    );
}

/// `p_nk = Σ_j |V_nj(k)|²` from the gauge, as the definition reads.
fn weights_of(bloch: &Bloch, wannier: &Wannier) -> Vec<Vec<f64>> {
    wannier
        .gauge
        .iter()
        .map(|gauge| {
            (0..bloch.bands())
                .map(|band| {
                    let mut total = 0.0;
                    for j in 0..gauge.cols() {
                        total += gauge.get(band, j).norm_sqr();
                    }
                    total
                })
                .collect()
        })
        .collect()
}

#[test]
fn an_isolated_group_gives_the_same_numbers_by_projection_as_by_removal() {
    let ctx = Ctx::new();
    let case = case();
    let bloch = &case.bloch;
    let weights = weights_of(bloch, &case.mixed);
    // Bands 1 and 2 carry the whole subspace and the rest none, exactly.
    for row in &weights {
        assert!((row[1] - 1.0).abs() < 1e-12 && (row[2] - 1.0).abs() < 1e-12);
        assert!(row[0] == 0.0 && row[3] == 0.0 && row[4] == 0.0);
    }
    let sum = |target: Vec<usize>| polarisation::Controls {
        bands: BANDS,
        cutoff: CUTOFF,
        target,
        elements: Elements::Automatic,
    };
    let removed = polarisation::ladder(&ctx, bloch, &sum(vec![1, 2]), &[3, 4, 5]).unwrap();
    let (projected, reduced) =
        polarisation::ladder_projected(&ctx, bloch, &sum(Vec::new()), &[3, 4, 5], &weights)
            .unwrap();
    // Bit for bit, counts and labels included: a weight of zero leaves a
    // transition as it was and a weight of one removes it.
    assert_eq!(projected, removed);
    assert_eq!(reduced, vec![0, 0, 0]);
    let velocities = qemicore_wannier::head::Velocities::Local;
    let by_removal =
        qemicore_wannier::head::ladder(&ctx, bloch, &sum(vec![1, 2]), &[3, 4, 5], velocities)
            .unwrap();
    let by_projection = qemicore_wannier::head::ladder_projected(
        &ctx,
        bloch,
        &sum(Vec::new()),
        &[3, 4, 5],
        velocities,
        &weights,
    )
    .unwrap();
    assert_eq!(by_projection, by_removal);
    let settings = controls(Screening::Constrained).interactions;
    assert_eq!(
        crpa::screen(&ctx, bloch, &case.mixed, &projected[2], &settings).unwrap(),
        crpa::screen(&ctx, bloch, &case.mixed, &removed[2], &settings).unwrap()
    );
    // The method takes the isolated path and records no projection.
    let screened = crpa::run(&ctx, bloch, &case.mixed, &controls(Screening::Constrained)).unwrap();
    assert!(
        screened
            .interactions
            .screening
            .as_ref()
            .unwrap()
            .projected
            .is_none()
    );
}

#[test]
fn an_entangled_subspace_is_screened_by_the_projected_polarisation_of_the_dense_route() {
    let ctx = Ctx::new();
    let case = case();
    let bloch = &case.bloch;
    // Two functions disentangled from the three lowest bands — two full,
    // one empty — so every state is partly in the subspace.
    let trials = [
        Trial::gaussian(CENTRES[1].0, 0, 0, CENTRES[1].1),
        Trial::gaussian(CENTRES[2].0, 0, 0, CENTRES[2].1),
    ];
    let overlaps = overlaps::run(&ctx, bloch, 0..3, &trials).unwrap();
    let subspace = qemicore_wannier::disentangle::run(
        &ctx,
        bloch,
        &overlaps,
        &qemicore_wannier::disentangle::Windows {
            outer: (-100.0, f64::INFINITY),
            frozen: None,
        },
        &qemicore_wannier::disentangle::Controls::default(),
    )
    .unwrap();
    assert!(subspace.converged);
    let wannier = mlwf::run(
        &ctx,
        bloch,
        &subspace.overlaps,
        &mlwf::Controls {
            reality_check: false,
            ..mlwf::Controls::default()
        },
    )
    .unwrap();
    let weights = weights_of(bloch, &wannier);
    let mut mixed = 0;
    for row in &weights {
        assert!((row[0] + row[1] + row[2] - 2.0).abs() < 1e-10);
        assert!(row[3] == 0.0 && row[4] == 0.0);
        mixed += row[..3]
            .iter()
            .filter(|&&p| p > 1e-3 && p < 1.0 - 1e-3)
            .count();
    }
    assert!(mixed > 27, "{mixed}");

    let projected = crpa::run(&ctx, bloch, &wannier, &controls(Screening::Constrained)).unwrap();
    let rpa = crpa::run(&ctx, bloch, &wannier, &controls(Screening::Full)).unwrap();
    let record = projected.interactions.screening.as_ref().unwrap();
    assert_eq!(projected.interactions.kind, Kind::CrpaStatic);
    let info = record.projected.as_ref().unwrap();
    assert_eq!(info.bands, vec![0, 1, 2]);
    assert!(info.reduced_transitions > 0 && info.mixed_states >= mixed);
    assert!(!record.equals_rpa);
    // Every element against bare plus the dense correction built from the
    // projected double sum.
    let error = compare(
        &ctx,
        bloch,
        &wannier,
        &projected,
        &Removal::Weights(&weights),
    );
    assert!(error < 1e-10, "{error:e}");
    // Between the RPA and the bare interaction, on site.
    for i in 0..2 {
        let (u, r, b) = (
            projected.interactions.density[3 * i],
            rpa.interactions.density[3 * i],
            projected.bare.density[3 * i],
        );
        assert!(r < u && u < b, "{r} {u} {b}");
    }
    println!(
        "entangled subspace of the five-band model, 2 functions from 3 bands: U bare {:.5}, projected cRPA {:.5}, RPA {:.5} Ha; {} mixed states, {} reduced transitions; dense route agrees to {error:.1e}",
        projected.bare.density[0],
        projected.interactions.density[0],
        rpa.interactions.density[0],
        info.mixed_states,
        info.reduced_transitions
    );
}
