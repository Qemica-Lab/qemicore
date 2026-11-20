//! The static polarisation against independent references: matrix elements
//! by a direct sum over plane-wave coefficients and by completeness, the
//! polarisation by the textbook double sum over all ordered pairs, and the
//! `q²` law of an insulator's head.
//!
//! The Lindhard function of the homogeneous electron gas is **not** checked:
//! it is the response of a metal, and the polarisation of a metal is refused.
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

use common::Stream;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::{complex::Complex, hermitian};
use qemicore_wannier::{
    CMatrix,
    bloch::Bloch,
    polarisation::{self, Controls, Elements},
};

fn largest_difference(a: &CMatrix, b: &CMatrix) -> f64 {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    let mut worst: f64 = 0.0;
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        worst = worst.max((*x - *y).abs());
    }
    worst
}

fn largest(a: &CMatrix) -> f64 {
    a.as_slice().iter().map(|z| z.abs()).fold(0.0, f64::max)
}

/// Bands 0 and 1 full, the rest empty.
fn insulating(ctx: &Ctx, mesh: [usize; 3]) -> Bloch {
    let built = common::five(mesh, 2).build(ctx);
    common::occupied(ctx, &built.bloch, |_, band| f64::from(u8::from(band < 2)))
}

#[test]
fn matrix_elements_by_transform_equal_direct_sums_over_coefficients() {
    let ctx = Ctx::new();
    let bloch = insulating(&ctx, [3, 2, 1]);
    let mut stream = Stream(5);
    let mut pick = |n: usize| ((stream.next() * n as f64) as usize).min(n - 1);
    let mut largest_element: f64 = 0.0;
    let tables = common::mode_tables(&bloch);
    for _ in 0..60 {
        let (k, q) = (pick(6), pick(6));
        let (n, m) = (pick(5), pick(5));
        let vectors: Vec<[i32; 3]> = (0..4)
            .map(|_| [pick(5) as i32 - 2, pick(5) as i32 - 2, pick(5) as i32 - 2])
            .collect();
        let computed =
            polarisation::matrix_elements(&ctx, &bloch, (k, n), (q, m), &vectors).unwrap();
        for (value, g) in computed.iter().zip(&vectors) {
            let direct = common::direct_element(&bloch, &tables, (k, n), (q, m), *g);
            assert!(
                (*value - direct).abs() < 1e-13,
                "k={k} n={n} q={q} m={m} G={g:?}: {value:?} vs {direct:?}"
            );
            largest_element = largest_element.max(direct.abs());
        }
    }
    // The sample is not a list of zeros.
    assert!(largest_element > 0.3);
    // At q = 0, G = 0 the element is the overlap of two states.
    for n in 0..5 {
        let overlaps =
            polarisation::matrix_elements(&ctx, &bloch, (4, n), (0, n), &[[0, 0, 0]]).unwrap();
        assert!((overlaps[0] - Complex::ONE).abs() < 1e-12);
    }
}

/// A complete set at two mesh points: every plane wave with `|n_i| ≤ 2` is
/// spanned. The first 27 states are random unitary combinations of the inner
/// plane waves `|n_i| ≤ 1`, the other 98 are the outer plane waves
/// themselves.
fn complete(ctx: &Ctx) -> Bloch {
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for n0 in -2..=2_i32 {
        for n1 in -2..=2_i32 {
            for n2 in -2..=2_i32 {
                let mode = [n0, n1, n2];
                if mode.iter().all(|x| x.abs() <= 1) {
                    inner.push(mode);
                } else {
                    outer.push(mode);
                }
            }
        }
    }
    let modes: Vec<[i32; 3]> = inner.iter().chain(&outer).copied().collect();
    let total = modes.len();
    assert_eq!((inner.len(), total), (27, 125));
    let mut stream = Stream(11);
    let mut coefficients = Vec::new();
    for _ in 0..2 {
        let unitary = common::random_unitary(ctx, 27, &mut stream);
        let mut states = Vec::with_capacity(total);
        for n in 0..total {
            let mut state = vec![Complex::ZERO; total];
            if n < 27 {
                for (row, slot) in state.iter_mut().take(27).enumerate() {
                    *slot = unitary.get(row, n);
                }
            } else {
                state[n] = Complex::ONE;
            }
            states.push(state);
        }
        coefficients.push(states);
    }
    let levels: Vec<f64> = (0..total).map(|n| n as f64).collect();
    Bloch::new(
        ctx,
        common::cubic(6.0),
        [2, 1, 1],
        [8, 8, 8],
        vec![levels.clone(); 2],
        vec![vec![1.0; total]; 2],
        vec![modes; 2],
        coefficients,
    )
    .unwrap()
}

#[test]
fn matrix_elements_sum_to_one_over_a_complete_set_of_bands() {
    let ctx = Ctx::new();
    let bloch = complete(&ctx);
    let total = bloch.bands();
    // Σ_m |⟨ψ_nk|exp(−i(q+G)·r)|ψ_m,k+q⟩|² = ⟨ψ_nk|ψ_nk⟩ = 1 whenever the
    // shifted state stays inside the basis: an inner state moved by at most
    // one reciprocal vector per axis. k = 1, q = 1 folds by G₀ = (1, 0, 0).
    let sum = |k: usize, n: usize, q: usize, g: [i32; 3]| -> f64 {
        let mut value = 0.0;
        for m in 0..total {
            value += polarisation::matrix_elements(&ctx, &bloch, (k, n), (q, m), &[g]).unwrap()[0]
                .norm_sqr();
        }
        value
    };
    for (k, n, q, g) in [
        (0, 3, 0, [1, -1, 0]),
        (0, 11, 1, [0, 1, 1]),
        (1, 20, 1, [-2, 1, 0]),
    ] {
        let value = sum(k, n, q, g);
        assert!((value - 1.0).abs() < 1e-12, "{k} {n} {q} {g:?}: {value}");
    }
    // Moved by two, part of the state leaves the basis and the sum falls
    // short: the rule above is not satisfied trivially.
    let short = sum(0, 5, 0, [2, 0, 0]);
    assert!(short < 0.95 && short > 0.05, "{short}");
}

#[test]
fn the_polarisation_equals_the_double_sum_over_all_ordered_pairs() {
    let ctx = Ctx::new();
    let bloch = insulating(&ctx, [3, 2, 1]);
    let controls = Controls {
        bands: 5,
        cutoff: 1.5,
        target: Vec::new(),
        elements: Elements::Automatic,
    };
    let computed = polarisation::run(&ctx, &bloch, &controls).unwrap();
    // The two routes to the matrix elements agree to rounding, and each is
    // compared with the double sum below. On this small problem the
    // automatic choice is the sum over coefficients.
    let by_transform = polarisation::run(
        &ctx,
        &bloch,
        &Controls {
            elements: Elements::Transform,
            ..controls.clone()
        },
    )
    .unwrap();
    let by_coefficients = polarisation::run(
        &ctx,
        &bloch,
        &Controls {
            elements: Elements::Coefficients,
            ..controls.clone()
        },
    )
    .unwrap();
    assert_eq!(by_coefficients, computed);
    for (a, b) in by_transform.points.iter().zip(&computed.points) {
        assert_eq!(a.vectors, b.vectors);
        assert!(largest_difference(&a.matrix, &b.matrix) < 1e-15);
    }
    assert_eq!(computed.points.len(), 6);
    assert_eq!(computed.removed, 0);
    // Two full bands to three empty ones at 6 × 6 pairs of mesh points.
    assert_eq!(computed.kept, 6 * 6 * 6);
    assert!(computed.smallest_gap > 0.5);
    let cell = bloch.cell();
    let mut scale: f64 = 0.0;
    for (q, point) in computed.points.iter().enumerate() {
        // The basis is every G inside the cutoff, counted independently.
        let kq = bloch.kpoint(q);
        let mut inside = 0;
        for g0 in -4..=4 {
            for g1 in -4..=4 {
                for g2 in -4..=4 {
                    let v = cell.reciprocal([
                        kq[0] + f64::from(g0),
                        kq[1] + f64::from(g1),
                        kq[2] + f64::from(g2),
                    ]);
                    if 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) <= 1.5 + 1e-12 {
                        inside += 1;
                    }
                }
            }
        }
        assert_eq!(point.vectors.len(), inside, "mesh point {q}");
        assert!(point.squares.windows(2).all(|pair| pair[0] <= pair[1]));
        let reference = common::dense_polarisation(&bloch, 5, &[], q, &point.vectors);
        let error = largest_difference(&point.matrix, &reference).max(largest_difference(
            &by_transform.points[q].matrix,
            &reference,
        ));
        scale = scale.max(largest(&reference));
        assert!(error < 1e-13, "mesh point {q}: {error:e}");
        // Hermitian exactly, and negative semidefinite.
        for i in 0..inside {
            assert_eq!(point.matrix.get(i, i).im, 0.0);
            for j in 0..i {
                assert_eq!(point.matrix.get(i, j), point.matrix.get(j, i).conj());
            }
        }
        let (values, _) = hermitian::eigh(&ctx, &point.matrix).unwrap();
        assert!(values.iter().all(|x| *x <= 1e-14), "{values:?}");
        assert!(values[0] < -1e-4);
    }
    assert!(scale > 1e-3);
    // Charge conservation: at q = 0 the G = 0 row and column vanish.
    let gamma = &computed.points[0];
    assert_eq!(gamma.vectors[0], [0, 0, 0]);
    for i in 0..gamma.vectors.len() {
        assert!(gamma.matrix.get(0, i).abs() < 1e-14 && gamma.matrix.get(i, 0).abs() < 1e-14);
    }
    // The response function is real in real space, whatever the states:
    // P_{GG'}(q) = [P_{−G,−G'}(−q)]*. Mesh point 2 is q = (1/3, 0, 0), mesh
    // point 4 its negative folded back by (1, 0, 0).
    let (plus, minus) = (&computed.points[2], &computed.points[4]);
    for (i, gi) in plus.vectors.iter().enumerate() {
        for (j, gj) in plus.vectors.iter().enumerate() {
            let find = |g: &[i32; 3]| {
                let image = [-g[0] - 1, -g[1], -g[2]];
                minus.vectors.iter().position(|x| *x == image).unwrap()
            };
            let mirrored = minus.matrix.get(find(gi), find(gj)).conj();
            assert!((plus.matrix.get(i, j) - mirrored).abs() < 1e-15);
        }
    }
    // The model has no time-reversal symmetry — its bands at k and −k
    // differ — so a sum that assumed it would have failed the comparison
    // with the double sum above.
    let asymmetry = (0..5)
        .map(|n| (bloch.eigenvalues(2)[n] - bloch.eigenvalues(4)[n]).abs())
        .fold(0.0, f64::max);
    assert!(asymmetry > 1e-3, "{asymmetry:e}");

    // A lower cutoff is the leading block, bit for bit.
    let lower = polarisation::run(
        &ctx,
        &bloch,
        &Controls {
            cutoff: 0.8,
            ..controls.clone()
        },
    )
    .unwrap();
    assert_eq!(computed.truncated(0.8).unwrap(), lower);
    assert!(lower.largest() < computed.largest());
    // Several band counts in one pass equal one run per band count.
    let ladder = polarisation::ladder(&ctx, &bloch, &controls, &[3, 4, 5]).unwrap();
    for (rung, bands) in ladder.iter().zip([3, 4, 5]) {
        let alone = polarisation::run(
            &ctx,
            &bloch,
            &Controls {
                bands,
                ..controls.clone()
            },
        )
        .unwrap();
        assert_eq!((rung.bands, rung.kept), (bands, alone.kept));
        assert_eq!(rung.kept, 36 * 2 * (bands - 2));
        for (a, b) in rung.points.iter().zip(&alone.points) {
            assert!(largest_difference(&a.matrix, &b.matrix) < 1e-15);
        }
    }
}

#[test]
fn a_target_group_removes_its_own_transitions_and_may_be_partially_filled() {
    let ctx = Ctx::new();
    let built = common::five([3, 2, 1], 2).build(&ctx);
    // Band 0 full, band 1 half full at some mesh points and full at others,
    // band 2 a quarter full at one point: bands 1 and 2 are a metallic target.
    let filling = |k: usize, band: usize| match band {
        0 => 1.0,
        1 => [1.0, 0.5, 1.0, 0.7, 0.2, 1.0][k],
        2 => [0.0, 0.25, 0.0, 0.0, 0.0, 0.0][k],
        _ => 0.0,
    };
    let bloch = common::occupied(&ctx, &built.bloch, filling);
    let controls = Controls {
        bands: 5,
        cutoff: 1.2,
        target: vec![1, 2],
        elements: Elements::Automatic,
    };
    let constrained = polarisation::run(&ctx, &bloch, &controls).unwrap();
    assert!(constrained.removed > 0 && constrained.kept > 0);
    let by_transform = polarisation::run(
        &ctx,
        &bloch,
        &Controls {
            elements: Elements::Transform,
            ..controls.clone()
        },
    )
    .unwrap();
    for (a, b) in by_transform.points.iter().zip(&constrained.points) {
        assert!(largest_difference(&a.matrix, &b.matrix) < 1e-15);
    }
    for (q, point) in constrained.points.iter().enumerate() {
        let reference = common::dense_polarisation(&bloch, 5, &[1, 2], q, &point.vectors);
        let error = largest_difference(&point.matrix, &reference);
        assert!(error < 1e-13, "mesh point {q}: {error:e}");
        let (values, _) = hermitian::eigh(&ctx, &point.matrix).unwrap();
        assert!(values.iter().all(|x| *x <= 1e-14));
    }
    // The same occupations without a target are a metal, refused by name;
    // so is a target that leaves a partially filled band outside.
    for target in [Vec::new(), vec![1]] {
        let refused = polarisation::run(
            &ctx,
            &bloch,
            &Controls {
                target,
                ..controls.clone()
            },
        )
        .unwrap_err();
        assert!(format!("{refused:?}").contains("the polarisation of a metal"));
    }
    // Every band in the target: nothing is left, and the matrices are zero.
    let insulating = insulating(&ctx, [3, 2, 1]);
    let nothing = polarisation::run(
        &ctx,
        &insulating,
        &Controls {
            target: vec![0, 1, 2, 3, 4],
            ..controls.clone()
        },
    )
    .unwrap();
    assert_eq!((nothing.kept, nothing.removed), (0, 216));
    assert!(
        nothing
            .points
            .iter()
            .all(|point| largest(&point.matrix) == 0.0)
    );
    // A full (or empty) target has no internal transition: nothing is
    // removed and the constrained polarisation is the full one.
    let full = polarisation::run(
        &ctx,
        &insulating,
        &Controls {
            target: Vec::new(),
            ..controls.clone()
        },
    )
    .unwrap();
    for target in [vec![0, 1], vec![3, 4]] {
        let same = polarisation::run(
            &ctx,
            &insulating,
            &Controls {
                target,
                ..controls.clone()
            },
        )
        .unwrap();
        assert_eq!(same.removed, 0);
        assert_eq!(same.points, full.points);
    }
}

#[test]
fn the_head_of_an_insulator_falls_as_the_square_of_the_wavevector() {
    let ctx = Ctx::new();
    let step = std::f64::consts::TAU / 5.0;
    // (q, P₀₀(q)) at the first mesh points along the long axis.
    let heads = |divisions: usize, count: usize| -> Vec<(f64, f64)> {
        let bloch = insulating(&ctx, [divisions, 1, 1]);
        let computed = polarisation::run(
            &ctx,
            &bloch,
            &Controls {
                bands: 5,
                cutoff: 0.3,
                target: Vec::new(),
                elements: Elements::Automatic,
            },
        )
        .unwrap();
        (1..=count)
            .map(|index| {
                let point = &computed.points[index];
                // The head is the shortest q + G, here G = 0.
                assert_eq!(point.vectors[0], [0, 0, 0]);
                let q = step * index as f64 / divisions as f64;
                assert!((point.squares[0] - q * q).abs() < 1e-12);
                (q, point.matrix.get(0, 0).re)
            })
            .collect()
    };
    let coarse_mesh = heads(16, 3);
    let fine_mesh = heads(32, 2);
    let [(q1, p1), (q2, p2), (q3, p3)] = coarse_mesh[..] else {
        panic!("three wavevectors were requested");
    };
    assert!(p1 < 0.0 && p2 < p1 && p3 < p2);
    // P₀₀(q) = A q² + B q⁴ through the two smallest wavevectors …
    let (r1, r2) = (p1 / (q1 * q1), p2 / (q2 * q2));
    let b = (r2 - r1) / (q2 * q2 - q1 * q1);
    let a = r1 - b * q1 * q1;
    // … is quadratic to leading order (the ratio at the two is near one),
    assert!((r2 / r1 - 1.0).abs() < 0.1, "{r1} {r2}");
    // predicts the third wavevector to the size of the next term,
    let predicted = (a + b * q3 * q3) * q3 * q3;
    assert!((predicted / p3 - 1.0).abs() < 2e-2, "{predicted} {p3}");
    // and predicts half the smallest wavevector, measured on a mesh of twice
    // the points, better still.
    let (q0, p0) = fine_mesh[0];
    let r0 = p0 / (q0 * q0);
    assert!((r0 / (a + b * q0 * q0) - 1.0).abs() < 3e-3, "{r0} {a}");
    assert!((r0 / a - 1.0).abs() < (r1 / a - 1.0).abs());
    // The exponent between neighbouring wavevectors tends to two.
    let exponent = |(qa, pa): (f64, f64), (qb, pb): (f64, f64)| (pb / pa).ln() / (qb / qa).ln();
    let (coarse, fine) = (exponent((q1, p1), (q2, p2)), exponent((q0, p0), (q1, p1)));
    assert!((fine - 2.0).abs() < 0.03 && (fine - 2.0).abs() < (coarse - 2.0).abs());
    // The same wavevector on the two meshes: the k sum is converged.
    let (_, doubled) = fine_mesh[1];
    assert!((doubled / p1 - 1.0).abs() < 1e-3);
    println!(
        "model insulator, head of P: P00/q² = {r0:.6}, {r1:.6}, {r2:.6} at q = {q0:.4}, {q1:.4}, {q2:.4} Bohr⁻¹ (exponents {fine:.4}, {coarse:.4}); \
         extrapolated A = {a:.6}, dielectric constant without local fields 1 − 4πA = {:.4}",
        1.0 - 4.0 * std::f64::consts::PI * a
    );
}
