//! Independent Fourier sums and execution/resource contracts, no reference engine.
use qemicore_common::ctx::Ctx;
use qemicore_tensor::fft::{Direction, Plan};

fn input(n: usize) -> Vec<[f64; 2]> {
    (0..n)
        .map(|j| {
            [
                ((j * 17 % 31) as f64 - 15.) / 16.,
                ((j * 11 % 23) as f64 - 11.) / 12.,
            ]
        })
        .collect()
}

fn direct(x: &[[f64; 2]], shape: [usize; 3], direction: Direction) -> Vec<[f64; 2]> {
    let address = |i: usize| {
        [
            i / (shape[1] * shape[2]),
            i / shape[2] % shape[1],
            i % shape[2],
        ]
    };
    (0..x.len())
        .map(|k| {
            let freq = address(k);
            let mut result = [0.; 2];
            for (j, &[re, im]) in x.iter().enumerate() {
                let pos = address(j);
                let cycles =
                    (0..3).fold(0., |s, a| s + (freq[a] * pos[a]) as f64 / shape[a] as f64);
                let sign = if direction == Direction::Forward {
                    -1.
                } else {
                    1.
                };
                let (s, c) = (sign * std::f64::consts::TAU * cycles).sin_cos();
                result[0] += re * c - im * s;
                result[1] += re * s + im * c;
            }
            if direction == Direction::Inverse {
                result = result.map(|v| v / x.len() as f64);
            }
            result
        })
        .collect()
}

fn close(a: &[[f64; 2]], b: &[[f64; 2]], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        for channel in 0..2 {
            assert!(
                (a[channel] - b[channel]).abs() < tol,
                "index {i}, channel {channel}: {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn all_radices_and_mixed_radix_lines_match_direct_dft_both_directions() {
    let ctx = Ctx::new();
    for n in [
        1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 27, 30, 32, 45, 50, 60, 64, 75, 81,
        125,
    ] {
        let x = input(n);
        for axis in 0..3 {
            let mut shape = [1; 3];
            shape[axis] = n;
            let plan = Plan::new(shape).unwrap();
            for dir in [Direction::Forward, Direction::Inverse] {
                let result = plan.transform(&ctx, &x, dir).unwrap();
                close(result.values(), &direct(&x, shape, dir), 3e-10);
                assert_eq!(result.plan(), plan);
                assert_eq!(result.direction(), dir);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn anisotropic_3d_transform_matches_independent_sum_and_round_trips() {
    let ctx = Ctx::new();
    for shape in [[4, 3, 5], [5, 2, 3], [3, 5, 4], [6, 3, 2]] {
        let p = Plan::new(shape).unwrap();
        let x = input(p.point_count());
        let original = x.clone();
        for dir in [Direction::Forward, Direction::Inverse] {
            close(
                p.transform(&ctx, &x, dir).unwrap().values(),
                &direct(&x, shape, dir),
                3e-11,
            );
        }
        let forward = p.transform(&ctx, &x, Direction::Forward).unwrap();
        let back = p
            .transform(&ctx, forward.values(), Direction::Inverse)
            .unwrap();
        close(back.values(), &x, 2e-13);
        assert_eq!(x, original);
    }
}

#[test]
fn constant_impulse_and_signed_plane_wave_fix_normalization_and_order() {
    let ctx = Ctx::new();
    let p = Plan::new([4, 3, 5]).unwrap();
    let n = p.point_count();
    let constant = vec![[2., -3.]; n];
    let mut expected = vec![[0.; 2]; n];
    expected[0] = [2. * n as f64, -3. * n as f64];
    close(
        p.transform(&ctx, &constant, Direction::Forward)
            .unwrap()
            .values(),
        &expected,
        2e-12,
    );
    let mut impulse = vec![[0.; 2]; n];
    impulse[0] = [1., 0.];
    close(
        p.transform(&ctx, &impulse, Direction::Forward)
            .unwrap()
            .values(),
        &vec![[1., 0.]; n],
        1e-15,
    );
    // (-1, 1, -2) is at the unshifted FFT address (3, 1, 3).
    let wave: Vec<_> = (0..n)
        .map(|j| {
            let phase = std::f64::consts::TAU
                * (-((j / 15) as f64) / 4. + (j / 5 % 3) as f64 / 3. - 2. * (j % 5) as f64 / 5.);
            let (s, c) = phase.sin_cos();
            [c, s]
        })
        .collect();
    expected.fill([0.; 2]);
    expected[(3 * 3 + 1) * 5 + 3] = [n as f64, 0.];
    close(
        p.transform(&ctx, &wave, Direction::Forward)
            .unwrap()
            .values(),
        &expected,
        2e-12,
    );
}

#[test]
fn parseval_and_real_field_hermitian_symmetry_hold() {
    let ctx = Ctx::new();
    let p = Plan::new([8, 9, 10]).unwrap();
    let mut x = input(p.point_count());
    for z in &mut x {
        z[1] = 0.;
    }
    let y = p.transform(&ctx, &x, Direction::Forward).unwrap();
    let norm = |v: &[[f64; 2]]| v.iter().fold(0., |s, z| s + z[0] * z[0] + z[1] * z[1]);
    assert!((norm(&x) - norm(y.values()) / x.len() as f64).abs() < 2e-10);
    for (j, a) in y.values().iter().enumerate() {
        let address = [j / 90, j / 10 % 9, j % 10];
        let minus = std::array::from_fn::<_, 3, _>(|i| {
            (p.dimensions()[i] - address[i]) % p.dimensions()[i]
        });
        let b = y.values()[(minus[0] * 9 + minus[1]) * 10 + minus[2]];
        assert!((a[0] - b[0]).abs() < 1e-11 && (a[1] + b[1]).abs() < 1e-11);
    }
}

#[test]
fn cyclic_convolution_matches_direct_real_space_convolution() {
    let ctx = Ctx::new();
    let p = Plan::new([1, 1, 30]).unwrap();
    let x = input(30);
    let mut y = input(30);
    y.rotate_left(7);
    let a = p.transform(&ctx, &x, Direction::Forward).unwrap();
    let b = p.transform(&ctx, &y, Direction::Forward).unwrap();
    let multiply =
        |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let product: Vec<_> = a
        .values()
        .iter()
        .zip(b.values())
        .map(|(&a, &b)| multiply(a, b))
        .collect();
    let result = p.transform(&ctx, &product, Direction::Inverse).unwrap();
    let expected: Vec<_> = (0..30)
        .map(|j| {
            (0..30).fold([0.; 2], |s, k| {
                let z = multiply(x[k], y[(j + 30 - k) % 30]);
                [s[0] + z[0], s[1] + z[1]]
            })
        })
        .collect();
    close(result.values(), &expected, 1e-12);
}

#[test]
fn invalid_shapes_lengths_nonfinite_input_and_numeric_overflow_are_refused() {
    for shape in [[0, 1, 1], [7, 1, 1], [11, 1, 1]] {
        assert_eq!(Plan::new(shape).unwrap_err().code(), "INVALID_INPUT");
    }
    for shape in [
        [usize::MAX, 1, 1],
        [1_000_000, 1_000_000, 1_000_000],
        [512; 3],
    ] {
        assert_eq!(Plan::new(shape).unwrap_err().code(), "UNSUPPORTED");
    }
    let ctx = Ctx::new();
    let p = Plan::new([2, 1, 1]).unwrap();
    assert_eq!(
        p.transform(&ctx, &[], Direction::Forward)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for z in [[bad, 0.], [0., bad]] {
            assert_eq!(
                p.transform(&ctx, &[z; 2], Direction::Forward)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
    }
    assert_eq!(
        p.transform(&ctx, &[[f64::MAX, 0.]; 2], Direction::Forward)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_admission_retained_lifetime_and_failed_scratch_reservations_release() {
    let p = Plan::new([8, 9, 10]).unwrap();
    let x = input(p.point_count());
    let work = p.work_plan();
    assert_eq!(work.peak_bytes, work.retained_bytes + work.scratch_bytes);
    for limit in [0, work.retained_bytes, work.peak_bytes - 1] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            p.transform(&ctx, &x, Direction::Forward)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(work.peak_bytes);
    let first = p.transform(&ctx, &x, Direction::Forward).unwrap();
    assert_eq!(ctx.memory().used(), work.retained_bytes);
    assert_eq!(
        p.transform(&ctx, first.values(), Direction::Inverse)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), work.retained_bytes);
    drop(first);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(work.peak_bytes + work.retained_bytes);
    let first = p.transform(&ctx, &x, Direction::Forward).unwrap();
    let second = p
        .transform(&ctx, first.values(), Direction::Inverse)
        .unwrap();
    assert_eq!(ctx.memory().used(), 2 * work.retained_bytes);
    close(second.values(), &x, 1e-12);
    drop((first, second));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn work_plans_are_bounded_allocation_free_and_round_up_both_classes() {
    for shape in [[1; 3], [256; 3], [1_000_000, 1, 1]] {
        let p = Plan::new(shape).unwrap();
        let w = p.work_plan();
        assert!(w.retained_bytes >= p.point_count() as u64 * 16);
        assert!(w.scratch_bytes >= *shape.iter().max().unwrap() as u64 * 48 + 65536);
        assert_eq!(w.retained_bytes % (1 << 20), 0);
        assert_eq!(w.scratch_bytes % (1 << 20), 0);
    }
}

#[test]
fn precancellation_and_mid_execution_cancellation_leave_no_reservations() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let p = Plan::new([1; 3]).unwrap();
    assert_eq!(
        p.transform(&ctx, &[[1., 0.]], Direction::Forward)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let ctx = Ctx::new();
    let p = Plan::new([128, 128, 32]).unwrap();
    let x = input(p.point_count());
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
        let result = p.transform(&ctx, &x, Direction::Forward);
        done.store(true, Ordering::Release);
        assert_eq!(result.unwrap_err().code(), "CANCELLED");
    });
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(x, input(p.point_count()));
}

#[test]
fn thread_counts_and_admitted_memory_limits_preserve_every_bit() {
    let p = Plan::new([12, 9, 10]).unwrap();
    let x = input(p.point_count());
    let bits = |v: &[[f64; 2]]| v.iter().map(|z| z.map(f64::to_bits)).collect::<Vec<_>>();
    for dir in [Direction::Forward, Direction::Inverse] {
        let reference = bits(p.transform(&Ctx::new(), &x, dir).unwrap().values());
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for extra in [0, 16 << 20] {
                let ctx = Ctx::new().with_memory_limit(p.work_plan().peak_bytes + extra);
                let actual = pool.install(|| bits(p.transform(&ctx, &x, dir).unwrap().values()));
                assert_eq!(actual, reference);
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn multimegabyte_field_round_trip_keeps_exact_retained_accounting() {
    let p = Plan::new([64, 64, 32]).unwrap();
    let work = p.work_plan();
    assert_eq!(work.retained_bytes, p.point_count() as u64 * 16);
    assert!(work.retained_bytes > 1 << 20);
    let ctx = Ctx::new().with_memory_limit(work.peak_bytes + work.retained_bytes);
    let x = input(p.point_count());
    let y = p.transform(&ctx, &x, Direction::Forward).unwrap();
    assert_eq!(ctx.memory().used(), work.retained_bytes);
    let z = p.transform(&ctx, y.values(), Direction::Inverse).unwrap();
    close(z.values(), &x, 1e-12);
    assert_eq!(ctx.memory().used(), 2 * work.retained_bytes);
    drop((y, z));
    assert_eq!(ctx.memory().used(), 0);
}
