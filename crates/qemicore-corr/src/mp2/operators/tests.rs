use super::*;
use qemicore_ints::repulsion::Repulsion;
use qemicore_tensor::dense::Matrix;

fn reference<'a>(c: &'a Matrix<f64>, e: &'a [f64], occupied: usize) -> Reference<'a> {
    Reference {
        coefficients: c,
        orbital_energies: e,
        occupied,
    }
}

fn compare(a: &Mp2Result, b: &Mp2Result) {
    for (a, b) in [
        (a.correlation, b.correlation),
        (a.same_spin, b.same_spin),
        (a.opposite_spin, b.opposite_spin),
        (a.smallest_denominator, b.smallest_denominator),
    ] {
        assert!((a - b).abs() < 2e-10, "{a} != {b}");
    }
    assert_eq!(a.frozen_core, b.frozen_core);
}

fn energies(n: usize, occupied: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            if i < occupied {
                -1. + 0.1 * i as f64
            } else {
                0.4 + 0.2 * i as f64
            }
        })
        .collect()
}

#[test]
fn restricted_and_unrestricted_components_keep_the_fitted_hamiltonian() {
    let (fitted, dense, c, n) = crate::ao2mo::fitted_tests::fixture();
    let e = energies(n, 5);
    let ctx = Ctx::new();
    let provider = Repulsion::Fitted(fitted);
    for frozen in [0, 1, 5] {
        let settings = Settings {
            mp2: Mp2Settings {
                frozen_core: Some(frozen),
                fno_threshold: None,
            },
            ..Settings::default()
        };
        let r = reference(&c, &e, 5);
        let got = run_restricted(&ctx, &provider, r, settings).unwrap();
        let expected = super::super::run(&ctx, &dense, &c, &e, 5, settings.mp2).unwrap();
        compare(&got, &expected);
        let open = run_unrestricted(&ctx, &provider, r, r, settings).unwrap();
        compare(&got, &open);
        assert!(got.fitting.is_none() && open.fitting.is_none());
        assert_eq!(got.budget.omitted.len(), 3);
        assert_eq!(open.budget.omitted.len(), 3);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn independent_spin_frames_and_empty_beta_match_native_dense_sums() {
    let (fitted, dense, c, n) = crate::ao2mo::fitted_tests::fixture();
    let mut beta = c.clone();
    for mu in 0..n {
        beta.set(mu, 0, c.get(mu, 1));
        beta.set(mu, 1, c.get(mu, 0));
    }
    let ctx = Ctx::new();
    let provider = Repulsion::Fitted(fitted);
    for (oa, ob, frozen) in [(4, 3, 0), (4, 3, 1), (2, 0, 0)] {
        let (ea, eb) = (energies(n, oa), energies(n, ob));
        let a = reference(&c, &ea, oa);
        let b = reference(&beta, &eb, ob);
        let settings = Settings {
            mp2: Mp2Settings {
                frozen_core: Some(frozen),
                fno_threshold: None,
            },
            ..Settings::default()
        };
        let got = run_unrestricted(&ctx, &provider, a, b, settings).unwrap();
        let expected = super::super::run_unrestricted(&ctx, &dense, a, b, settings.mp2).unwrap();
        compare(&got, &expected);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn restricted_fno_preserves_the_full_minus_truncated_correction() {
    let (fitted, dense, c, n) = crate::ao2mo::fitted_tests::fixture();
    let ctx = Ctx::new();
    let e = energies(n, 3);
    let provider = Repulsion::Fitted(fitted);
    for threshold in [1e-8, 0.5] {
        let settings = Settings {
            mp2: Mp2Settings {
                frozen_core: Some(1),
                fno_threshold: Some(threshold),
            },
            ..Settings::default()
        };
        let got = run_restricted(&ctx, &provider, reference(&c, &e, 3), settings).unwrap();
        let expected = super::super::run(&ctx, &dense, &c, &e, 3, settings.mp2).unwrap();
        compare(&got, &expected);
        let (a, b) = (got.fno.unwrap(), expected.fno.unwrap());
        assert_eq!((a.kept, a.discarded), (b.kept, b.discarded));
        assert!((a.discarded_occupation - b.discarded_occupation).abs() < 2e-10);
        assert!((a.correction - b.correction).abs() < 2e-10);
        assert!((got.correlation + a.correction - a.full_correlation).abs() < 1e-14);
        assert_eq!(got.budget.omitted.len(), 3);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn small() -> (Matrix<f64>, Vec<f64>, Repulsion) {
    let c = Matrix::identity(2);
    let mut eri = vec![0.; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[((p * 2 + q) * 2 + r) * 2 + s] = ((p + q + 1) * (r + s + 1)) as f64 / 100.;
                }
            }
        }
    }
    (c, vec![-0.7, 0.4], Repulsion::Dense(eri))
}

#[test]
fn exact_short_held_and_cancelled_budgets_release_all_regions() {
    let (c, e, provider) = small();
    let r = reference(&c, &e, 1);
    for fno in [None, Some(0.1)] {
        let settings = Settings {
            mp2: Mp2Settings {
                fno_threshold: fno,
                ..Mp2Settings::default()
            },
            ..Settings::default()
        };
        let bytes = workspace_bytes(r, None, settings).unwrap();
        let exact = Ctx::new().with_memory_limit(bytes);
        let got = run_restricted(&exact, &provider, r, settings).unwrap();
        assert!((got.correlation - 0.04_f64.powi(2) / -2.2).abs() < 1e-14);
        assert_eq!(exact.memory().used(), 0);
        let held = Reservation::new(&exact, 1 << 20).unwrap();
        assert!(matches!(
            run_restricted(&exact, &provider, r, settings),
            Err(QError::MemoryExceeded { .. })
        ));
        drop(held);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert!(matches!(
            run_restricted(&short, &provider, r, settings),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(short.memory().used(), 0);
        exact.cancel_token().cancel();
        assert!(matches!(
            run_restricted(&exact, &provider, r, settings),
            Err(QError::Cancelled { .. })
        ));
    }
    let bytes = workspace_bytes(r, Some(r), Settings::default()).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    run_unrestricted(&exact, &provider, r, r, Settings::default()).unwrap();
    assert_eq!(exact.memory().used(), 0);
    assert!(
        workspace_bytes(
            r,
            None,
            Settings {
                provider_workspace_bytes: u64::MAX,
                ..Settings::default()
            }
        )
        .is_err()
    );
}

#[test]
fn invalid_settings_nonfinite_inputs_and_overflowed_denominators_are_refused() {
    let (c, e, provider) = small();
    let ctx = Ctx::new();
    let r = reference(&c, &e, 1);
    let fno = Settings {
        mp2: Mp2Settings {
            fno_threshold: Some(0.1),
            ..Mp2Settings::default()
        },
        ..Settings::default()
    };
    assert!(run_unrestricted(&ctx, &provider, r, r, fno).is_err());
    for bad in [
        vec![f64::NAN, 0.4],
        vec![-f64::MAX, f64::MAX],
        vec![0.4, -0.7],
        vec![-0.7],
    ] {
        let r = reference(&c, &bad, 1);
        assert!(run_restricted(&ctx, &provider, r, Settings::default()).is_err());
        assert!(run_unrestricted(&ctx, &provider, r, r, Settings::default()).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    // The reused dense/RI energy kernels must not turn -infinity into a zero correction.
    let bad = [-f64::MAX, f64::MAX];
    assert!(
        super::super::run(
            &ctx,
            provider.as_dense().unwrap(),
            &c,
            &bad,
            1,
            Mp2Settings::default()
        )
        .is_err()
    );
    let r = reference(&c, &bad, 1);
    assert!(
        super::super::run_unrestricted(
            &ctx,
            provider.as_dense().unwrap(),
            r,
            r,
            Mp2Settings::default()
        )
        .is_err()
    );
}

#[test]
fn results_are_thread_identical() {
    let (c, e, provider) = small();
    let r = reference(&c, &e, 1);
    let mut previous = None;
    for threads in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let closed = run_restricted(&ctx, &provider, r, Settings::default()).unwrap();
                let open = run_unrestricted(&ctx, &provider, r, r, Settings::default()).unwrap();
                [
                    closed.correlation.to_bits(),
                    closed.same_spin.to_bits(),
                    closed.opposite_spin.to_bits(),
                    open.correlation.to_bits(),
                ]
            });
        if let Some(old) = previous.replace(bits) {
            assert_eq!(old, bits);
        }
    }
}
