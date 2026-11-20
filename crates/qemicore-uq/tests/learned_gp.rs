//! The Gaussian-process algebra against dense formulas written here.
//!
//! Every reference in this file is computed without the code under test: the
//! kernels are written as functions of the distance `r` (the module writes
//! them in the squared distance), the derivative blocks as the Cartesian
//! derivatives of the squared exponential, and every solve and determinant
//! goes through an eigendecomposition where the module uses a Cholesky
//! factor.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{SplitMix64, dot, solve_by_eigen, symmetric};
use qemicore_common::ctx::Ctx;
use qemicore_tensor::linalg;
use qemicore_uq::learned::MAX_OBSERVATIONS;
use qemicore_uq::learned::gp::{self, Fit, Hyper, Point, Search, Settings};
use qemicore_uq::learned::kernel::Kernel;

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// The correlation as a function of the distance, as the textbooks write it.
fn correlation(kernel: Kernel, r: f64, length_scale: f64) -> f64 {
    match kernel {
        Kernel::SquaredExponential => (-r * r / (2.0 * length_scale * length_scale)).exp(),
        Kernel::Matern52 => {
            let t = 5.0_f64.sqrt() * r / length_scale;
            (1.0 + t + 5.0 * r * r / (3.0 * length_scale * length_scale)) * (-t).exp()
        }
    }
}

fn fixed(kernel: Kernel, length_scale: f64, nugget: f64) -> Settings {
    Settings {
        kernel,
        hyper: Hyper::Fixed {
            length_scale,
            nugget,
        },
    }
}

fn values_only<'a>(xs: &'a [Vec<f64>], ys: &[f64]) -> Vec<Point<'a>> {
    xs.iter()
        .zip(ys)
        .map(|(x, &value)| Point {
            features: x,
            value,
            directions: &[],
            derivatives: &[],
        })
        .collect()
}

/// The dense posterior at `query`: mean and unexplained-variance fraction.
fn dense_posterior(
    kernel: Kernel,
    length_scale: f64,
    nugget: f64,
    xs: &[Vec<f64>],
    ys: &[f64],
    query: &[f64],
) -> (f64, f64) {
    let n = xs.len();
    let mean = ys.iter().sum::<f64>() / n as f64;
    let centred: Vec<f64> = ys.iter().map(|y| y - mean).collect();
    let matrix = symmetric(n, |i, j| {
        correlation(kernel, distance(&xs[i], &xs[j]), length_scale)
            + if i == j { nugget } else { 0.0 }
    });
    let cross: Vec<f64> = xs
        .iter()
        .map(|x| correlation(kernel, distance(x, query), length_scale))
        .collect();
    let (weights, _) = solve_by_eigen(&matrix, &centred);
    let (explained, _) = solve_by_eigen(&matrix, &cross);
    (mean + dot(&cross, &weights), 1.0 - dot(&cross, &explained))
}

#[test]
fn the_posterior_matches_the_dense_formula_in_one_and_two_dimensions() {
    let ctx = Ctx::new();
    let line: Vec<Vec<f64>> = [0.0, 0.7, 1.1, 2.0, 2.6, 3.9]
        .iter()
        .map(|&x| vec![x])
        .collect();
    let line_values: Vec<f64> = line
        .iter()
        .map(|x| (1.3 * x[0]).sin() + 0.2 * x[0])
        .collect();
    let plane: Vec<Vec<f64>> = [
        [0.0, 0.0],
        [1.0, 0.2],
        [0.3, 1.1],
        [1.4, 1.5],
        [2.0, 0.6],
        [0.8, 2.2],
        [2.3, 2.1],
    ]
    .iter()
    .map(|p| p.to_vec())
    .collect();
    let plane_values: Vec<f64> = plane
        .iter()
        .map(|p| (p[0] - 1.0).powi(2) * p[1].cos() - 0.5 * p[1])
        .collect();
    let cases: [(&[Vec<f64>], &[f64], &[&[f64]]); 2] = [
        (&line, &line_values, &[&[0.35], &[1.6], &[3.0], &[5.5]]),
        (
            &plane,
            &plane_values,
            &[&[0.5, 0.5], &[1.7, 1.0], &[2.9, 2.9]],
        ),
    ];
    for (xs, ys, queries) in cases {
        for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
            for (length_scale, nugget) in [(0.9, 1e-3), (1.7, 1e-6)] {
                let fit = gp::run(
                    &ctx,
                    &values_only(xs, ys),
                    &fixed(kernel, length_scale, nugget),
                )
                .expect("fit");
                assert_eq!(fit.jitter, 0.0);
                for query in queries {
                    let got = fit.predict(query).expect("predict");
                    let (mean, fraction) =
                        dense_posterior(kernel, length_scale, nugget, xs, ys, query);
                    assert!(
                        (got.mean - mean).abs() < 1e-8,
                        "{kernel:?} l={length_scale}: mean {} against {mean}",
                        got.mean
                    );
                    assert!(
                        (got.variance_fraction - fraction).abs() < 1e-8,
                        "{kernel:?} l={length_scale}: fraction {} against {fraction}",
                        got.variance_fraction
                    );
                    let deviation = (fit.signal_variance * (fraction + nugget)).sqrt();
                    assert!((got.deviation - deviation).abs() < 1e-8 * (1.0 + deviation));
                }
            }
        }
    }
}

#[test]
fn noise_free_interpolation_reproduces_the_training_targets() {
    let ctx = Ctx::new();
    let xs: Vec<Vec<f64>> = (0..9).map(|i| vec![0.4 * f64::from(i)]).collect();
    let ys: Vec<f64> = xs.iter().map(|x| (2.0 * x[0]).cos() - 3.0).collect();
    for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
        let fit = gp::run(&ctx, &values_only(&xs, &ys), &fixed(kernel, 0.6, 0.0)).expect("fit");
        for (x, y) in xs.iter().zip(&ys) {
            let got = fit.predict(x).expect("predict");
            assert!(
                (got.mean - y).abs() < 1e-9,
                "{kernel:?}: {} vs {y}",
                got.mean
            );
            assert!(got.variance_fraction < 1e-9);
        }
        // Between the points the model is not certain, and says so.
        assert!(fit.predict(&[0.2]).expect("predict").variance_fraction > 1e-6);
    }
}

/// The reported log marginal likelihood is `ln N(y; μ, σ̂²(C + ηI))`, with
/// `σ̂²` the closed-form maximiser, evaluated through an eigendecomposition.
#[test]
fn the_log_marginal_likelihood_matches_a_direct_evaluation() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64(11);
    let xs: Vec<Vec<f64>> = (0..12)
        .map(|_| vec![rng.between(0.0, 4.0), rng.between(-1.0, 1.0)])
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|x| x[0].sin() * x[1] + rng.normal() * 0.05)
        .collect();
    for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
        let (length_scale, nugget) = (1.1, 2e-3);
        let fit = gp::run(
            &ctx,
            &values_only(&xs, &ys),
            &fixed(kernel, length_scale, nugget),
        )
        .expect("fit");
        let n = xs.len();
        let mean = ys.iter().sum::<f64>() / n as f64;
        let centred: Vec<f64> = ys.iter().map(|y| y - mean).collect();
        let unit = symmetric(n, |i, j| {
            correlation(kernel, distance(&xs[i], &xs[j]), length_scale)
                + if i == j { nugget } else { 0.0 }
        });
        let (solved, _) = solve_by_eigen(&unit, &centred);
        let variance = dot(&centred, &solved) / n as f64;
        assert!((fit.signal_variance - variance).abs() < 1e-10 * variance);

        let full = symmetric(n, |i, j| variance * unit.get(i, j));
        let (weights, log_determinant) = solve_by_eigen(&full, &centred);
        let direct = -0.5 * dot(&centred, &weights)
            - 0.5 * log_determinant
            - 0.5 * n as f64 * std::f64::consts::TAU.ln();
        assert!(
            (fit.log_marginal_likelihood - direct).abs() < 1e-8,
            "{kernel:?}: {} against {direct}",
            fit.log_marginal_likelihood
        );
    }
}

/// Data drawn from a process with a known length scale give that length
/// scale back.
///
/// Forty points on a line ten length scales long, drawn through the
/// eigendecomposition of the generating covariance. Over the eight draws the
/// estimate of `ln ℓ` scatters by about 0.02 under the squared exponential
/// and 0.08 under the Matérn kernel, whose length scale the data determine
/// less sharply. The bracket is three of the larger: each draw within 0.25
/// of the truth in `ln ℓ` (a factor 1.28) and the mean of the eight within
/// `0.25/√8 ≈ 0.09`.
#[test]
fn the_hyperparameter_search_recovers_the_generating_length_scale() {
    let ctx = Ctx::new();
    let (count, truth, noise) = (40, 1.0, 1e-6);
    for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
        let mut total = 0.0;
        for seed in 0..8_u64 {
            let mut rng = SplitMix64(1000 + seed);
            let xs: Vec<Vec<f64>> = (0..count).map(|_| vec![rng.between(0.0, 10.0)]).collect();
            let covariance = symmetric(count, |i, j| {
                correlation(kernel, distance(&xs[i], &xs[j]), truth)
                    + if i == j { noise } else { 0.0 }
            });
            let (values, vectors) = linalg::eigh(&ctx, &covariance).expect("eigh");
            let mut ys = vec![0.0; count];
            for (k, value) in values.iter().enumerate() {
                let amplitude = value.max(0.0).sqrt() * rng.normal();
                for (y, v) in ys.iter_mut().zip(vectors.column(k)) {
                    *y += amplitude * v;
                }
            }
            let fit = gp::run(
                &ctx,
                &values_only(&xs, &ys),
                &Settings {
                    kernel,
                    hyper: Hyper::MaximumLikelihood(Search::default()),
                },
            )
            .expect("fit");
            let search = fit.search.expect("a search ran");
            assert!(!search.length_scale_at_bound, "{kernel:?} seed {seed}");
            let log_ratio = (fit.length_scale / truth).ln();
            println!("{kernel:?} seed {seed}: ln(fitted / true length scale) = {log_ratio:+.3}");
            assert!(
                log_ratio.abs() < 0.25,
                "{kernel:?} seed {seed}: length scale {} for a truth of {truth}",
                fit.length_scale
            );
            total += log_ratio;
        }
        assert!(
            (total / 8.0).abs() < 0.09,
            "{kernel:?}: mean log ratio {}",
            total / 8.0
        );
    }
}

/// The search is a pure function of its input: the same data give the same
/// fit bit for bit, and its likelihood is no worse than any fixed candidate
/// on the first grid.
#[test]
fn the_search_is_deterministic_and_no_worse_than_its_own_grid() {
    let ctx = Ctx::new();
    let xs: Vec<Vec<f64>> = (0..14).map(|i| vec![0.3 * f64::from(i)]).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|x| (1.7 * x[0]).sin() + 0.1 * x[0] * x[0])
        .collect();
    let settings = Settings {
        kernel: Kernel::Matern52,
        hyper: Hyper::MaximumLikelihood(Search::default()),
    };
    let first = gp::run(&ctx, &values_only(&xs, &ys), &settings).expect("fit");
    let second = gp::run(&ctx, &values_only(&xs, &ys), &settings).expect("fit");
    assert_eq!(first, second);
    let report = first.search.expect("search");
    assert_eq!(report.evaluations, 7 * 5 * 5);
    for length_scale in [0.1, 0.5, 1.0, 3.0, 10.0] {
        for nugget in [1e-10, 1e-6, 1e-2] {
            if let Ok(candidate) = gp::run(
                &ctx,
                &values_only(&xs, &ys),
                &fixed(Kernel::Matern52, length_scale, nugget),
            ) && candidate.jitter == 0.0
            {
                assert!(
                    first.log_marginal_likelihood >= candidate.log_marginal_likelihood - 1e-9,
                    "the search missed ({length_scale}, {nugget})"
                );
            }
        }
    }
}

/// Points in the plane with both partial derivatives observed.
struct Planar {
    xs: Vec<Vec<f64>>,
    values: Vec<f64>,
    gradients: Vec<[f64; 2]>,
}

fn surface(p: &[f64]) -> (f64, [f64; 2]) {
    let value = (1.1 * p[0]).sin() * (0.7 * p[1]).cos() + 0.3 * p[0] * p[1];
    let dx = 1.1 * (1.1 * p[0]).cos() * (0.7 * p[1]).cos() + 0.3 * p[1];
    let dy = -0.7 * (1.1 * p[0]).sin() * (0.7 * p[1]).sin() + 0.3 * p[0];
    (value, [dx, dy])
}

fn planar(points: &[[f64; 2]]) -> Planar {
    let xs: Vec<Vec<f64>> = points.iter().map(|p| p.to_vec()).collect();
    let (values, gradients) = xs.iter().map(|x| surface(x)).unzip();
    Planar {
        xs,
        values,
        gradients,
    }
}

const AXES: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

fn with_gradients(data: &Planar) -> Vec<Point<'_>> {
    data.xs
        .iter()
        .zip(&data.values)
        .zip(&data.gradients)
        .map(|((x, &value), gradient)| Point {
            features: x,
            value,
            directions: &AXES,
            derivatives: gradient,
        })
        .collect()
}

/// The posterior with derivative observations against the dense formula,
/// built from the Cartesian derivatives of the squared exponential:
/// `∂k/∂x_a = −Δ_a k/ℓ²`, `∂²k/∂x_a∂x′_b = (δ_ab/ℓ² − Δ_aΔ_b/ℓ⁴) k`.
#[test]
fn derivative_observations_match_the_dense_formula() {
    let ctx = Ctx::new();
    let data = planar(&[[0.0, 0.1], [1.2, 0.4], [0.5, 1.5], [1.9, 1.8], [2.4, 0.2]]);
    let (length_scale, nugget) = (1.3, 1e-5);
    let fit = gp::run(
        &ctx,
        &with_gradients(&data),
        &fixed(Kernel::SquaredExponential, length_scale, nugget),
    )
    .expect("fit");
    let n = data.xs.len();
    assert_eq!(fit.observations(), 3 * n);

    // Observation `p` is `(point, None)` for a value or `(point, axis)`.
    let label = |p: usize| {
        if p < n {
            (p, None)
        } else {
            ((p - n) / 2, Some((p - n) % 2))
        }
    };
    let l2 = length_scale * length_scale;
    let block = |x: &[f64], a: Option<usize>, y: &[f64], b: Option<usize>| -> f64 {
        let k = correlation(Kernel::SquaredExponential, distance(x, y), length_scale);
        let delta = [x[0] - y[0], x[1] - y[1]];
        match (a, b) {
            (None, None) => k,
            (Some(a), None) => -delta[a] / l2 * k,
            (None, Some(b)) => delta[b] / l2 * k,
            (Some(a), Some(b)) => {
                (f64::from(u8::from(a == b)) / l2 - delta[a] * delta[b] / (l2 * l2)) * k
            }
        }
    };
    let total = 3 * n;
    let matrix = symmetric(total, |p, q| {
        let ((i, a), (j, b)) = (label(p), label(q));
        let value = block(&data.xs[i], a, &data.xs[j], b);
        if p == q {
            value * (1.0 + nugget)
        } else {
            value
        }
    });
    let mean = data.values.iter().sum::<f64>() / n as f64;
    let mut targets: Vec<f64> = data.values.iter().map(|v| v - mean).collect();
    for gradient in &data.gradients {
        targets.extend_from_slice(gradient);
    }
    let (weights, _) = solve_by_eigen(&matrix, &targets);
    for query in [[0.8, 0.9], [2.0, 1.0], [3.5, 3.0]] {
        let cross: Vec<f64> = (0..total)
            .map(|p| {
                let (i, a) = label(p);
                block(&query, None, &data.xs[i], a)
            })
            .collect();
        let (explained, _) = solve_by_eigen(&matrix, &cross);
        let got = fit.predict(&query).expect("predict");
        assert!((got.mean - (mean + dot(&cross, &weights))).abs() < 1e-8);
        assert!((got.variance_fraction - (1.0 - dot(&cross, &explained))).abs() < 1e-8);
    }
}

/// A noise-free fit reproduces the gradients it was given: the slope of the
/// posterior mean at a training point, by central difference, is the
/// observed derivative. Both kernels.
#[test]
fn the_posterior_mean_has_the_observed_gradients() {
    let ctx = Ctx::new();
    let data = planar(&[[0.0, 0.1], [1.2, 0.4], [0.5, 1.5], [1.9, 1.8]]);
    for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
        let fit = gp::run(&ctx, &with_gradients(&data), &fixed(kernel, 1.4, 1e-12)).expect("fit");
        let h = 1e-5;
        for (x, gradient) in data.xs.iter().zip(&data.gradients) {
            for axis in 0..2 {
                let (mut plus, mut minus) = (x.clone(), x.clone());
                plus[axis] += h;
                minus[axis] -= h;
                let slope = (fit.predict(&plus).expect("predict").mean
                    - fit.predict(&minus).expect("predict").mean)
                    / (2.0 * h);
                assert!(
                    (slope - gradient[axis]).abs() < 1e-5,
                    "{kernel:?}: slope {slope} against {}",
                    gradient[axis]
                );
            }
        }
    }
}

/// At a fixed set of configurations, adding their gradients reduces the test
/// error: six configurations of a smooth surface, 400 seeded test points.
#[test]
fn gradient_observations_reduce_the_error_at_fixed_configurations() {
    let ctx = Ctx::new();
    let data = planar(&[
        [0.2, 0.3],
        [1.5, 0.2],
        [2.6, 0.9],
        [0.4, 1.9],
        [1.4, 1.3],
        [2.5, 2.4],
    ]);
    let mut rng = SplitMix64(5);
    let queries: Vec<[f64; 2]> = (0..400)
        .map(|_| [rng.between(0.2, 2.6), rng.between(0.2, 2.4)])
        .collect();
    for kernel in [Kernel::SquaredExponential, Kernel::Matern52] {
        let settings = fixed(kernel, 1.5, 1e-10);
        let rms = |fit: &Fit| {
            let sum: f64 = queries
                .iter()
                .map(|q| (fit.predict(q).expect("predict").mean - surface(q).0).powi(2))
                .sum();
            (sum / queries.len() as f64).sqrt()
        };
        let energies =
            rms(&gp::run(&ctx, &values_only(&data.xs, &data.values), &settings).expect("fit"));
        let both = rms(&gp::run(&ctx, &with_gradients(&data), &settings).expect("fit"));
        println!("{kernel:?}: rms error {energies:.3e} on energies, {both:.3e} with gradients");
        assert!(
            both < 0.5 * energies,
            "{kernel:?}: {both:e} with gradients against {energies:e} without"
        );
    }
}

/// The leave-one-configuration-out errors against the definition: predict
/// each value from the other configurations, their gradients included and
/// its own left out, with the mean held at the full-sample mean.
#[test]
fn leave_one_out_matches_refitting_without_each_configuration() {
    let ctx = Ctx::new();
    let data = planar(&[[0.0, 0.1], [1.2, 0.4], [0.5, 1.5], [1.9, 1.8], [2.4, 0.2]]);
    let (length_scale, nugget) = (1.1, 1e-4);
    let n = data.xs.len();
    let mean = data.values.iter().sum::<f64>() / n as f64;
    let l2 = length_scale * length_scale;
    let block = |x: &[f64], a: Option<usize>, y: &[f64], b: Option<usize>| -> f64 {
        let k = correlation(Kernel::SquaredExponential, distance(x, y), length_scale);
        let delta = [x[0] - y[0], x[1] - y[1]];
        match (a, b) {
            (None, None) => k,
            (Some(a), None) => -delta[a] / l2 * k,
            (None, Some(b)) => delta[b] / l2 * k,
            (Some(a), Some(b)) => {
                (f64::from(u8::from(a == b)) / l2 - delta[a] * delta[b] / (l2 * l2)) * k
            }
        }
    };
    for gradients in [false, true] {
        let points = if gradients {
            with_gradients(&data)
        } else {
            values_only(&data.xs, &data.values)
        };
        let fit = gp::run(
            &ctx,
            &points,
            &fixed(Kernel::SquaredExponential, length_scale, nugget),
        )
        .expect("fit");
        for left_out in 0..n {
            // Observations of every other configuration.
            let mut labels: Vec<(usize, Option<usize>)> = Vec::new();
            let mut targets = Vec::new();
            for i in (0..n).filter(|&i| i != left_out) {
                labels.push((i, None));
                targets.push(data.values[i] - mean);
            }
            if gradients {
                for i in (0..n).filter(|&i| i != left_out) {
                    for axis in 0..2 {
                        labels.push((i, Some(axis)));
                        targets.push(data.gradients[i][axis]);
                    }
                }
            }
            let matrix = symmetric(labels.len(), |p, q| {
                let ((i, a), (j, b)) = (labels[p], labels[q]);
                let value = block(&data.xs[i], a, &data.xs[j], b);
                if p == q {
                    value * (1.0 + nugget)
                } else {
                    value
                }
            });
            let cross: Vec<f64> = labels
                .iter()
                .map(|&(i, a)| block(&data.xs[left_out], None, &data.xs[i], a))
                .collect();
            let (weights, _) = solve_by_eigen(&matrix, &targets);
            let (explained, _) = solve_by_eigen(&matrix, &cross);
            let predicted = mean + dot(&cross, &weights);
            let residual = predicted - data.values[left_out];
            let deviation = (fit.signal_variance * (1.0 + nugget - dot(&cross, &explained))).sqrt();
            assert!(
                (fit.loo_residuals[left_out] - residual).abs() < 1e-8,
                "gradients={gradients}: {} against {residual}",
                fit.loo_residuals[left_out]
            );
            assert!((fit.loo_deviations[left_out] - deviation).abs() < 1e-8);
        }
    }
}

#[test]
fn jitter_escalation_is_reported_and_an_unrescuable_search_is_refused() {
    let ctx = Ctx::new();
    // Ten points a thousandth apart under a length scale of ten: the matrix
    // is all ones to sixteen digits.
    let xs: Vec<Vec<f64>> = (0..10).map(|i| vec![1e-3 * f64::from(i)]).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x[0].sin()).collect();
    let fit = gp::run(
        &ctx,
        &values_only(&xs, &ys),
        &fixed(Kernel::SquaredExponential, 10.0, 0.0),
    )
    .expect("fit");
    assert!(
        gp::JITTER_LADDER[1..].contains(&fit.jitter),
        "jitter {} is not a rung of the ladder",
        fit.jitter
    );

    // A search confined to candidates that are all singular finds nothing,
    // and says so; it does not add jitter to manufacture one.
    let error = gp::run(
        &ctx,
        &values_only(&xs, &ys),
        &Settings {
            kernel: Kernel::SquaredExponential,
            hyper: Hyper::MaximumLikelihood(Search {
                length_scale: Some((1e3, 1e4)),
                nugget: (1e-300, 1e-290),
                grid: (3, 2),
                rounds: 2,
            }),
        },
    )
    .expect_err("every candidate is singular");
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("positive-definite"), "{error}");
}

#[test]
fn malformed_training_data_is_refused() {
    let ctx = Ctx::new();
    let settings = fixed(Kernel::Matern52, 1.0, 1e-8);
    let refused = |points: &[Point<'_>], needle: &str| {
        let error = gp::run(&ctx, points, &settings).expect_err(needle);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(needle), "{error}");
    };
    let point = |features: &'static [f64], value: f64| Point {
        features,
        value,
        directions: &[],
        derivatives: &[],
    };
    refused(&[], "no training configurations");
    refused(
        &[point(&[0.0, 1.0], 1.0), point(&[0.5], 2.0)],
        "descriptor of length 1",
    );
    refused(&[point(&[0.0], 1.0), point(&[f64::NAN], 2.0)], "non-finite");
    refused(
        &[point(&[0.0], 1.0), point(&[1.0], f64::INFINITY)],
        "non-finite",
    );
    // The same descriptor twice: a singular kernel whatever the nugget.
    refused(
        &[point(&[0.0], 1.0), point(&[1.0], 2.0), point(&[0.0], 3.0)],
        "singular",
    );
    refused(
        &[point(&[0.0], 2.0), point(&[1.0], 2.0)],
        "nothing to regress",
    );
    refused(
        &[
            Point {
                features: &[0.0, 0.0],
                value: 1.0,
                directions: &[0.0, 0.0],
                derivatives: &[0.3],
            },
            point(&[1.0, 0.0], 2.0),
        ],
        "zero direction",
    );
    refused(
        &[
            Point {
                features: &[0.0, 0.0],
                value: 1.0,
                directions: &[1.0],
                derivatives: &[0.3],
            },
            point(&[1.0, 0.0], 2.0),
        ],
        "direction entries",
    );

    for hyper in [
        Hyper::Fixed {
            length_scale: 0.0,
            nugget: 0.0,
        },
        Hyper::Fixed {
            length_scale: 1.0,
            nugget: -1.0,
        },
        Hyper::Fixed {
            length_scale: f64::NAN,
            nugget: 0.0,
        },
        Hyper::MaximumLikelihood(Search {
            grid: (2, 5),
            ..Search::default()
        }),
        Hyper::MaximumLikelihood(Search {
            nugget: (1e-2, 1e-6),
            ..Search::default()
        }),
    ] {
        let points = [point(&[0.0], 1.0), point(&[1.0], 2.0), point(&[2.5], 0.0)];
        let error = gp::run(
            &ctx,
            &points,
            &Settings {
                kernel: Kernel::Matern52,
                hyper,
            },
        )
        .expect_err("malformed settings");
        assert_eq!(error.code(), "INVALID_INPUT", "{hyper:?}");
    }

    // A search needs three configurations; fixed hyperparameters do not.
    let two = [point(&[0.0], 1.0), point(&[1.0], 2.0)];
    let error = gp::run(&ctx, &two, &Settings::default()).expect_err("two points");
    assert!(error.to_string().contains("at least 3"), "{error}");
    assert!(gp::run(&ctx, &two, &settings).is_ok());

    let fit = gp::run(&ctx, &two, &settings).expect("fit");
    for query in [&[0.0, 1.0][..], &[f64::NAN][..]] {
        assert_eq!(fit.predict(query).unwrap_err().code(), "INVALID_INPUT");
    }
}

#[test]
fn the_ceiling_the_memory_budget_and_cancellation_are_enforced() {
    let settings = fixed(Kernel::Matern52, 1.0, 1e-6);
    let line = |count: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
        let xs: Vec<Vec<f64>> = (0..count).map(|i| vec![i as f64 * 0.37]).collect();
        let ys = xs.iter().map(|x| x[0].sin()).collect();
        (xs, ys)
    };

    // One observation past the ceiling: refused before any work.
    let (xs, ys) = line(MAX_OBSERVATIONS + 1);
    let error = gp::run(&Ctx::new(), &values_only(&xs, &ys), &settings).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("2048"), "{error}");
    // The ceiling counts derivative observations too.
    let direction = [1.0];
    let slopes: Vec<[f64; 1]> = xs.iter().map(|x| [x[0].cos()]).collect();
    let half: Vec<Point<'_>> = (0..=MAX_OBSERVATIONS / 2)
        .map(|i| Point {
            features: &xs[i],
            value: ys[i],
            directions: &direction,
            derivatives: &slopes[i],
        })
        .collect();
    let error = gp::run(&Ctx::new(), &half, &settings).expect_err("ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");

    // 400 observations need 1.3 MB of matrix and factor; one megabyte is
    // refused, and the budget is left as it was found.
    let (xs, ys) = line(400);
    assert!(gp::workspace_bytes(400, 1, 1) > 1 << 20);
    let tight = Ctx::new().with_memory_limit(1 << 20);
    let error = gp::run(&tight, &values_only(&xs, &ys), &settings).expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let (xs, ys) = line(8);
    let error = gp::run(&cancelled, &values_only(&xs, &ys), &settings).expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");

    // After a successful fit nothing is still reserved.
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let (xs, ys) = line(400);
    gp::run(&ctx, &values_only(&xs, &ys), &settings).expect("fit");
    assert_eq!(ctx.memory().used(), 0);
}
