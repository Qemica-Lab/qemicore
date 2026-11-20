use super::*;
use crate::driver::density_from_coefficients;

fn root<'a>(s: &'a Matrix<f64>, p: &'a Matrix<f64>, count: usize, scale: f64) -> Occupied<'a> {
    Occupied {
        overlap: s,
        density: p,
        count,
        scale,
        convergence: 1e-10,
    }
}
fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut a = Matrix::zeros(values.len(), values.len());
    for (i, &v) in values.iter().enumerate() {
        a.set(i, i, v);
    }
    a
}
fn assert_density(c: &Matrix<f64>, p: &Matrix<f64>, count: usize, scale: f64) {
    let actual = density_from_coefficients(c, count, c.rows(), scale);
    assert!(actual.axpy(-1., p).unwrap().max_abs() < 2e-12);
}

#[test]
fn matching_empty_partial_full_aufbau_frames_keep_all_bits() {
    let ctx = Ctx::new();
    let s = Matrix::identity(3);
    let f =
        Matrix::from_col_major(3, 3, vec![-2., 0.2, 0.1, 0.2, -1., -0.3, 0.1, -0.3, 1.]).unwrap();
    let (values, c) = crate::driver::diagonalize(&ctx, &f, &s).unwrap();
    for count in 0..=3 {
        for scale in [1., 2.] {
            let p = density_from_coefficients(&c, count, 3, scale);
            let (e, actual) = diagonalize(&ctx, &f, &s, root(&s, &p, count, scale)).unwrap();
            assert_eq!(
                e.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                actual
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                c.as_slice().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn non_aufbau_blocks_are_sorted_without_changing_the_projector() {
    let s = Matrix::identity(4);
    let f = diagonal(&[-3., -2., -1., 0.]);
    let p = diagonal(&[0., 2., 0., 2.]);
    let (energies, c) = diagonalize(&Ctx::new(), &f, &s, root(&s, &p, 2, 2.)).unwrap();
    assert_eq!(energies, [-2., 0., -3., -1.]);
    assert_density(&c, &p, 2, 2.);
    let fc = f.matmul(&c).unwrap();
    for (j, &e) in energies.iter().enumerate() {
        for i in 0..4 {
            assert!((fc.get(i, j) - e * c.get(i, j)).abs() < 1e-12);
        }
    }
}

#[test]
fn degenerate_occupied_virtual_eigenvalues_do_not_replace_the_state() {
    let s = Matrix::identity(3);
    let f = diagonal(&[-1., -1., 2.]);
    let (sin, cos) = 0.4_f64.sin_cos();
    let c = Matrix::from_col_major(3, 3, vec![cos, sin, 0., -sin, cos, 0., 0., 0., 1.]).unwrap();
    let p = density_from_coefficients(&c, 1, 3, 2.);
    let (energies, actual) = diagonalize(&Ctx::new(), &f, &s, root(&s, &p, 1, 2.)).unwrap();
    assert_density(&actual, &p, 1, 2.);
    for (got, want) in energies.iter().zip([-1., -1., 2.]) {
        assert!((got - want).abs() < 1e-12);
    }
}

#[test]
fn rectangular_metric_projector_preserves_only_the_retained_space() {
    let s = diagonal(&[4., 9., 0.]);
    let x = Matrix::from_col_major(3, 2, vec![0.5, 0., 0., 0., 1. / 3., 0.]).unwrap();
    let f = diagonal(&[-8., 9., 0.]);
    let mut p = diagonal(&[0., 2. / 9., 0.]);
    let (energies, c) = diagonalize(&Ctx::new(), &f, &x, root(&s, &p, 1, 2.)).unwrap();
    assert_eq!(energies, [1., -2.]);
    assert_density(&c, &p, 1, 2.);
    assert!(
        c.transpose()
            .matmul(&s)
            .unwrap()
            .matmul(&c)
            .unwrap()
            .axpy(-1., &Matrix::identity(2))
            .unwrap()
            .max_abs()
            < 1e-12
    );
    p.set(2, 2, 1.);
    assert_eq!(
        diagonalize(&Ctx::new(), &f, &x, root(&s, &p, 1, 2.))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn nonprojectors_nonstationary_states_and_invalid_inputs_are_refused() {
    let s = Matrix::identity(2);
    let f = diagonal(&[-1., 1.]);
    for p in [
        diagonal(&[0.4, 0.6]),
        diagonal(&[1., 1.]),
        diagonal(&[0., f64::NAN]),
        Matrix::from_col_major(2, 2, vec![0.5; 4]).unwrap(),
    ] {
        assert_eq!(
            diagonalize(&Ctx::new(), &f, &s, root(&s, &p, 1, 1.))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
    let p = diagonal(&[0., 1.]);
    for count in [3, usize::MAX] {
        assert_eq!(
            diagonalize(&Ctx::new(), &f, &s, root(&s, &p, count, 1.))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
    for scale in [0., 3., f64::NAN] {
        assert_eq!(
            diagonalize(&Ctx::new(), &f, &s, root(&s, &p, 1, scale))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
}

#[test]
fn fallback_is_worker_bitwise_and_releases_exact_short_occupied_admission() {
    let s = Matrix::identity(3);
    let f = diagonal(&[-2., -1., 1.]);
    let p = diagonal(&[0., 0., 2.]);
    let bytes = 16 * 3 * 3 * 8;
    let mut reference = None;
    for workers in [1, 2, 8] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let (e, c) = pool
            .install(|| diagonalize(&ctx, &f, &s, root(&s, &p, 1, 2.)))
            .unwrap();
        let bits: Vec<_> = e.iter().chain(c.as_slice()).map(|v| v.to_bits()).collect();
        if let Some(old) = &reference {
            assert_eq!(&bits, old);
        } else {
            reference = Some(bits);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        diagonalize(&short, &f, &s, root(&s, &p, 1, 2.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let occupied = Ctx::new().with_memory_limit(bytes);
    occupied.memory().reserve(1).unwrap();
    assert_eq!(
        diagonalize(&occupied, &f, &s, root(&s, &p, 1, 2.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(occupied.memory().used(), 1);
    occupied.memory().release(1);
    occupied.cancel_token().cancel();
    assert_eq!(
        diagonalize(&occupied, &f, &s, root(&s, &p, 1, 2.))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(occupied.memory().used(), 0);
}

#[test]
fn accounted_fallback_workspace_and_checked_sizes() {
    // Cross Reservation's 1 MiB threshold and the native QL eigensolver boundary.
    let n = 96;
    let s = Matrix::identity(n);
    let mut f = Matrix::zeros(n, n);
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        f.set(i, i, f64::from(u32::try_from(i).unwrap()));
    }
    p.set(n - 1, n - 1, 2.);
    let bytes = workspace_bytes(n).unwrap();
    assert!(bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let (_, c) = diagonalize(&ctx, &f, &s, root(&s, &p, 1, 2.)).unwrap();
    assert_density(&c, &p, 1, 2.);
    assert_eq!(ctx.memory().used(), 0);
    ctx.memory().reserve(1).unwrap();
    assert_eq!(
        diagonalize(&ctx, &f, &s, root(&s, &p, 1, 2.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    ctx.memory().release(1);
    assert!(workspace_bytes(usize::MAX).is_err());
}
