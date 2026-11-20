//! Public dual/nested-dual Fourier execution, with independent channel oracles.
use qemicore_common::ctx::Ctx;
use qemicore_tensor::{
    dual::{Dual, HyperDual},
    fft::{Direction, Plan},
    scalar::Scalar,
};

fn scalar(v: [f64; 4]) -> HyperDual {
    Dual {
        value: Dual {
            value: v[0],
            derivative: v[1],
        },
        derivative: Dual {
            value: v[2],
            derivative: v[3],
        },
    }
}
fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}
fn input(n: usize) -> Vec<[HyperDual; 2]> {
    (0..n)
        .map(|j| {
            std::array::from_fn(|i| {
                scalar(std::array::from_fn(|k| {
                    ((j * (k + 3) + i * 7) % 19) as f64 / 23. - 0.3
                }))
            })
        })
        .collect()
}
fn close(a: &[[HyperDual; 2]], b: &[[HyperDual; 2]], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        for (&a, &b) in a.iter().zip(b) {
            for (a, b) in channels(a).into_iter().zip(channels(b)) {
                assert!((a - b).abs() < tol, "{a:e} vs {b:e}");
            }
        }
    }
}
fn direct(x: &[[HyperDual; 2]], shape: [usize; 3], direction: Direction) -> Vec<[HyperDual; 2]> {
    let coord = |j: usize| {
        [
            j / (shape[1] * shape[2]),
            (j / shape[2]) % shape[1],
            j % shape[2],
        ]
    };
    (0..x.len())
        .map(|k| {
            let freq = coord(k);
            let mut out = [[0.; 4]; 2];
            for (j, z) in x.iter().enumerate() {
                let pos = coord(j);
                let phase = (0..3).fold(0., |s, a| s + (freq[a] * pos[a]) as f64 / shape[a] as f64)
                    * std::f64::consts::TAU;
                let (s, c) = (if direction == Direction::Forward {
                    -phase
                } else {
                    phase
                })
                .sin_cos();
                let [real, imaginary] = &mut out;
                for ((re, im), (a, b)) in real
                    .iter_mut()
                    .zip(imaginary)
                    .zip(channels(z[0]).into_iter().zip(channels(z[1])))
                {
                    *re += a * c - b * s;
                    *im += a * s + b * c;
                }
            }
            out.map(|v| {
                scalar(v.map(|v| {
                    if direction == Direction::Inverse {
                        v / x.len() as f64
                    } else {
                        v
                    }
                }))
            })
        })
        .collect()
}
fn multiply(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
fn bits(x: &[[HyperDual; 2]]) -> Vec<u64> {
    x.iter()
        .flatten()
        .flat_map(|&v| channels(v).map(f64::to_bits))
        .collect()
}

#[test]
fn public_first_and_mixed_channels_match_literal_dft_and_preserve_value_bits() {
    let ctx = Ctx::new();
    for shape in [[1; 3], [2, 3, 5], [5, 2, 3], [4, 5, 6]] {
        let plan = Plan::new(shape).unwrap();
        let x = input(plan.point_count());
        let values: Vec<_> = x.iter().map(|z| z.map(|v| v.value.value)).collect();
        for direction in [Direction::Forward, Direction::Inverse] {
            let result = plan.transform_scalar(&ctx, &x, direction).unwrap();
            close(result.values(), &direct(&x, shape, direction), 3e-11);
            let plain = plan.transform(&ctx, &values, direction).unwrap();
            for (a, b) in result.values().iter().zip(plain.values()) {
                assert_eq!(a.map(|v| v.value.value.to_bits()), b.map(f64::to_bits));
            }
            assert_eq!(result.plan(), plan);
            assert_eq!(result.direction(), direction);
        }
        let forward = plan.transform_scalar(&ctx, &x, Direction::Forward).unwrap();
        let back = plan
            .transform_scalar(&ctx, forward.values(), Direction::Inverse)
            .unwrap();
        close(back.values(), &x, 2e-13);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn public_fourier_convolution_obeys_independent_mixed_product_rule() {
    let ctx = Ctx::new();
    let plan = Plan::new([1, 1, 30]).unwrap();
    let x = input(30);
    let mut y = input(30);
    y.rotate_left(7);
    let a = plan.transform_scalar(&ctx, &x, Direction::Forward).unwrap();
    let b = plan.transform_scalar(&ctx, &y, Direction::Forward).unwrap();
    let product: Vec<_> = a
        .values()
        .iter()
        .zip(b.values())
        .map(|(a, b)| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]])
        .collect();
    let actual = plan
        .transform_scalar(&ctx, &product, Direction::Inverse)
        .unwrap();
    let expected: Vec<_> = (0..30)
        .map(|j| {
            let mut out = [[0.; 4]; 2];
            for k in 0..30 {
                let a = x[k].map(channels);
                let b = y[(j + 30 - k) % 30].map(channels);
                for (channel, terms) in [
                    vec![(0, 0)],
                    vec![(1, 0), (0, 1)],
                    vec![(2, 0), (0, 2)],
                    vec![(3, 0), (1, 2), (2, 1), (0, 3)],
                ]
                .iter()
                .enumerate()
                {
                    for &(u, v) in terms {
                        let z = multiply([a[0][u], a[1][u]], [b[0][v], b[1][v]]);
                        for i in 0..2 {
                            out[i][channel] += z[i];
                        }
                    }
                }
            }
            out.map(scalar)
        })
        .collect();
    close(actual.values(), &expected, 3e-12);
}

#[test]
fn parseval_holds_for_first_and_mixed_quadratic_observables() {
    let ctx = Ctx::new();
    let plan = Plan::new([4, 3, 5]).unwrap();
    let x = input(plan.point_count());
    let y = plan.transform_scalar(&ctx, &x, Direction::Forward).unwrap();
    let mut actual = HyperDual::ZERO;
    for z in y.values() {
        actual += z[0] * z[0] + z[1] * z[1];
    }
    actual /= scalar([x.len() as f64, 0., 0., 0.]);
    let mut expected = [0.; 4];
    for &z in x.iter().flatten() {
        let [v, a, b, ab] = channels(z);
        expected[0] += v * v;
        expected[1] += 2. * v * a;
        expected[2] += 2. * v * b;
        expected[3] += 2. * (a * b + v * ab);
    }
    for (a, b) in channels(actual).into_iter().zip(expected) {
        assert!((a - b).abs() < 3e-11);
    }
}

#[test]
fn scalar_storage_quotes_preserve_f64_and_charge_large_nested_fields() {
    for shape in [[1; 3], [64, 32, 32], [1_000_000, 1, 1], [256; 3]] {
        let plan = Plan::new(shape).unwrap();
        assert_eq!(plan.work_plan_for::<f64>().unwrap(), plan.work_plan());
        for bytes in [
            plan.work_plan_for::<Dual>().unwrap(),
            plan.work_plan_for::<HyperDual>().unwrap(),
        ] {
            assert_eq!(bytes.peak_bytes, bytes.retained_bytes + bytes.scratch_bytes);
            assert_eq!(bytes.peak_bytes % (1 << 20), 0);
        }
    }
    let plan = Plan::new([64, 32, 32]).unwrap();
    let work = plan.work_plan_for::<HyperDual>().unwrap();
    assert_eq!(work.retained_bytes, plan.point_count() as u64 * 64);
    assert_eq!(work.retained_bytes, 4 << 20);
    let x = input(plan.point_count());
    let original = bits(&x);
    for limit in [
        plan.work_plan().peak_bytes,
        work.retained_bytes,
        work.peak_bytes - 1,
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            plan.transform_scalar(&ctx, &x, Direction::Forward)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(work.peak_bytes);
    let first = plan.transform_scalar(&ctx, &x, Direction::Forward).unwrap();
    assert_eq!(ctx.memory().used(), work.retained_bytes);
    assert_eq!(
        plan.transform_scalar(&ctx, first.values(), Direction::Inverse)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(first);
    assert_eq!(ctx.memory().used(), 0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        plan.transform_scalar(&ctx, &x, Direction::Forward)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    let ctx = Ctx::new().with_memory_limit(work.peak_bytes + work.retained_bytes);
    let first = plan.transform_scalar(&ctx, &x, Direction::Forward).unwrap();
    let back = plan
        .transform_scalar(&ctx, first.values(), Direction::Inverse)
        .unwrap();
    close(back.values(), &x, 2e-12);
    assert_eq!(ctx.memory().used(), 2 * work.retained_bytes);
    drop((first, back));
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(bits(&x), original);
}

#[test]
fn nested_nonfinite_inputs_and_derivative_only_overflow_are_not_silently_dropped() {
    let ctx = Ctx::new();
    let plan = Plan::new([2, 1, 1]).unwrap();
    assert!(
        plan.transform_scalar::<HyperDual>(&ctx, &[], Direction::Forward)
            .is_err()
    );
    for channel in 0..4 {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for part in 0..2 {
                let mut x = input(2);
                let mut fields = channels(x[0][part]);
                fields[channel] = bad;
                x[0][part] = scalar(fields);
                let original = bits(&x);
                assert_eq!(
                    plan.transform_scalar(&ctx, &x, Direction::Forward)
                        .unwrap_err()
                        .code(),
                    "INVALID_INPUT"
                );
                assert_eq!(bits(&x), original);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
    for channel in 1..4 {
        let mut fields = [1., 0., 0., 0.];
        fields[channel] = f64::MAX;
        let x = [[scalar(fields), HyperDual::ZERO]; 2];
        assert_eq!(
            plan.transform_scalar(&ctx, &x, Direction::Forward)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nested_execution_cancels_after_admission_without_leaks_or_input_changes() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let plan = Plan::new([1; 3]).unwrap();
    assert_eq!(
        plan.transform_scalar(&ctx, &input(1), Direction::Forward)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let ctx = Ctx::new();
    let plan = Plan::new([128, 64, 32]).unwrap();
    let x = input(plan.point_count());
    let original = bits(&x);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                if ctx.memory().used() > 0 {
                    ctx.cancel_token().cancel();
                    break;
                }
                std::thread::yield_now();
            }
        });
        let result = plan.transform_scalar(&ctx, &x, Direction::Forward);
        done.store(true, Ordering::Release);
        assert_eq!(result.unwrap_err().code(), "CANCELLED");
    });
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(bits(&x), original);
}

#[test]
fn every_nested_channel_is_bitwise_independent_of_worker_and_admitted_memory() {
    let plan = Plan::new([12, 9, 10]).unwrap();
    let x = input(plan.point_count());
    for direction in [Direction::Forward, Direction::Inverse] {
        let expected = bits(
            plan.transform_scalar(&Ctx::new(), &x, direction)
                .unwrap()
                .values(),
        );
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for extra in [0, 16 << 20] {
                let ctx = Ctx::new().with_memory_limit(
                    plan.work_plan_for::<HyperDual>().unwrap().peak_bytes + extra,
                );
                let actual = pool
                    .install(|| bits(plan.transform_scalar(&ctx, &x, direction).unwrap().values()));
                assert_eq!(actual, expected);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}
