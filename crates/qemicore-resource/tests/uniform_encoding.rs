//! Native SF/DF adapter validation. Predeclared operator/eigenvalue gate:
//! 3e-12 Ha beyond the reported bound; layouts and diagnostic bits are exact.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::encoding::{
    DoubleFactors, alias, df_precision, sf_precision,
    uniform_encoding::{self, AngleBits},
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn summary(values: Vec<Vec<f64>>) -> DoubleFactors {
    DoubleFactors {
        rank: values.iter().filter(|v| !v.is_empty()).count(),
        eigenvectors: values.iter().map(Vec::len).sum(),
        eigenvalues: values,
        threshold: 0.0,
    }
}

fn matrix() -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![-0.71, 0.19, 0.19, -0.23]).unwrap()
}

fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    let out = qemicore_ops::jordan_wigner::hamiltonian(m, &vec![0.0; m.rows().pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    let trace: f64 = (0..m.rows()).map(|p| m.get(p, p)).sum();
    out.axpy(-trace, &Matrix::identity(out.rows())).unwrap()
}

fn scale(m: &Matrix<f64>, value: f64) -> Matrix<f64> {
    Matrix::zeros(m.rows(), m.cols()).axpy(value, m).unwrap()
}

fn rotated(values: &[f64], u: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(u.rows(), u.rows());
    for p in 0..u.rows() {
        for q in 0..u.rows() {
            out.set(
                p,
                q,
                values
                    .iter()
                    .enumerate()
                    .map(|(i, e)| e * u.get(p, i) * u.get(q, i))
                    .sum(),
            );
        }
    }
    out
}

// Independently enumerate comparator outcomes; do not read Table::counts.
fn probabilities(table: &alias::Table<'_>) -> Vec<f64> {
    let sigma = 1_usize << table.bits();
    let mut counts = vec![0_usize; table.rows().len()];
    for (row, entry) in table.rows().iter().enumerate() {
        for s in 0..sigma {
            counts[if (s as u64) < entry.keep {
                row
            } else {
                entry.alternate
            }] += 1;
        }
    }
    counts
        .iter()
        .map(|&c| c as f64 / (sigma * counts.len()) as f64)
        .collect()
}

fn failure(count: usize, index_bits: u32, angle_bits: u32) -> f64 {
    let density = count as f64 / (1_u64 << index_bits) as f64;
    let ideal = if density < 0.25 {
        0.0
    } else {
        (0.5 / density.sqrt()).acos()
    };
    let denominator = 2.0_f64.powi(i32::try_from(angle_bits).unwrap());
    let rounded = (ideal / std::f64::consts::TAU * denominator).round_ties_even() / denominator
        * std::f64::consts::TAU;
    (1.0 - density) * (1.0 - 4.0 * density * rounded.cos().powi(2)).powi(2)
}

fn squared(m: &Matrix<f64>) -> Matrix<f64> {
    scale(&m.matmul(m).unwrap(), 2.0)
        .axpy(-1.0, &Matrix::identity(m.rows()))
        .unwrap()
}

fn check_bound(ctx: &Ctx, ideal: &Matrix<f64>, actual: &Matrix<f64>, bound: f64) {
    let differences = eigh(ctx, &actual.axpy(-1.0, ideal).unwrap()).unwrap().0;
    assert!(differences.iter().all(|e| e.abs() <= bound + 3e-12));
    let left = eigh(ctx, ideal).unwrap().0;
    let right = eigh(ctx, actual).unwrap().0;
    assert!(
        left.iter()
            .zip(right)
            .all(|(a, b)| (a - b).abs() <= bound + 3e-12)
    );
}

#[test]
fn sf_combined_bound_covers_independent_noncommuting_fock_operators() {
    let ctx = Ctx::new();
    let t = matrix();
    let factors = vec![
        Matrix::from_col_major(2, 2, vec![0.21, -0.17, -0.17, 0.63]).unwrap(),
        Matrix::from_col_major(2, 2, vec![-0.41, 0.32, 0.32, 0.07]).unwrap(),
    ];
    let id = Matrix::identity(16);
    let mut ideal = centered(&t);
    for factor in &factors {
        let m = centered(factor);
        let norm: f64 = factor.as_slice().iter().map(|x| x.abs()).sum();
        ideal = ideal
            .axpy(0.5, &m.matmul(&m).unwrap())
            .unwrap()
            .axpy(-0.25 * norm * norm, &id)
            .unwrap();
    }
    for coefficient_bits in [1, 3] {
        for root in [1, 3, 12] {
            for conditional in [1, 4, 16] {
                let a = uniform_encoding::single(
                    &ctx,
                    &t,
                    &factors,
                    coefficient_bits,
                    AngleBits { root, conditional },
                )
                .unwrap();
                let f_root = failure(3, 2, root);
                let f_pair = failure(3, 2, conditional);
                let weights = probabilities(&a.coefficients.root);
                let mut actual = scale(&id, f_root);
                for (row, m) in std::iter::once(&t).chain(&factors).enumerate() {
                    let branch = sf_precision::prepare_branch(&ctx, m, coefficient_bits).unwrap();
                    let finite = scale(&centered(&branch.normalized), 1.0 - f_pair)
                        .axpy(f_pair, &id)
                        .unwrap();
                    let operator = if row == 0 { finite } else { squared(&finite) };
                    actual = actual
                        .axpy((1.0 - f_root) * weights[row], &operator)
                        .unwrap();
                }
                actual = scale(&actual, a.coefficients.lambda.as_hartree());
                check_bound(&ctx, &ideal, &actual, a.bound.as_hartree());
                assert_eq!(
                    a.bound.as_hartree().to_bits(),
                    (a.coefficients.bound.as_hartree() + a.preparation.bound.as_hartree())
                        .to_bits()
                );
                println!(
                    "UNIFORM_ADAPTER_FINGERPRINT SF {coefficient_bits} {root} {conditional} {} {}",
                    a.bound.as_hartree().to_bits(),
                    a.preparation.bound.as_hartree().to_bits()
                );
            }
        }
    }
}

#[test]
fn df_combined_bound_covers_compact_spectra_with_fixed_rotations() {
    let ctx = Ctx::new();
    let t = Matrix::from_col_major(
        3,
        3,
        vec![-0.7, 0.19, 0.03, 0.19, -0.23, -0.04, 0.03, -0.04, 0.12],
    )
    .unwrap();
    let factors = summary(vec![vec![], vec![-0.17, 0.83, 0.11], vec![0.37]]);
    let rotation =
        Matrix::from_col_major(3, 3, vec![0.6, 0.8, 0.0, -0.8, 0.6, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let (one, u) = eigh(&ctx, &t).unwrap();
    let id = Matrix::identity(64);
    let mut ideal = centered(&t);
    for values in &factors.eigenvalues {
        let m = centered(&rotated(values, &rotation));
        let norm: f64 = values.iter().map(|x| x.abs()).sum();
        ideal = ideal
            .axpy(0.5, &m.matmul(&m).unwrap())
            .unwrap()
            .axpy(-0.25 * norm * norm, &id)
            .unwrap();
    }
    for coefficient_bits in [1, 3] {
        for root in [1, 3, 12] {
            for conditional in [1, 4, 16] {
                let a = uniform_encoding::double(
                    &ctx,
                    &t,
                    &factors,
                    coefficient_bits,
                    AngleBits { root, conditional },
                )
                .unwrap();
                assert_eq!(a.coefficients.root_labels, [0, 2, 3]);
                let f_root = failure(3, 2, root);
                let weights = probabilities(&a.coefficients.root);
                let mut actual = scale(&id, f_root);
                for (row, &label) in a.coefficients.root_labels.iter().enumerate() {
                    let (values, rotation) = if label == 0 {
                        (&one, &u)
                    } else {
                        (&factors.eigenvalues[label - 1], &rotation)
                    };
                    let prepared =
                        df_precision::prepare_branch(&ctx, values, coefficient_bits).unwrap();
                    let f = failure(
                        values.len(),
                        if values.len() == 3 { 2 } else { 0 },
                        conditional,
                    );
                    let finite =
                        scale(&centered(&rotated(&prepared.normalized, rotation)), 1.0 - f)
                            .axpy(f, &id)
                            .unwrap();
                    actual = actual
                        .axpy(
                            (1.0 - f_root) * weights[row],
                            &if row == 0 { finite } else { squared(&finite) },
                        )
                        .unwrap();
                }
                actual = scale(&actual, a.coefficients.lambda.as_hartree());
                check_bound(&ctx, &ideal, &actual, a.bound.as_hartree());
                println!(
                    "UNIFORM_ADAPTER_FINGERPRINT DF {coefficient_bits} {root} {conditional} {} {}",
                    a.bound.as_hartree().to_bits(),
                    a.preparation.bound.as_hartree().to_bits()
                );
            }
        }
    }
}

#[test]
fn sf_triangular_padding_keeps_unavoidable_failure_and_zero_rows() {
    let ctx = Ctx::new();
    for n in [1, 2, 3, 4, 5, 8, 9, 16, 17] {
        let a = uniform_encoding::single(
            &ctx,
            &Matrix::identity(n),
            &[Matrix::zeros(n, n)],
            8,
            AngleBits {
                root: 64,
                conditional: 64,
            },
        )
        .unwrap();
        assert_eq!(a.preparation.root.valid_states(), 2);
        assert!(a.preparation.root.angle().is_none());
        let expected_bits = 2 * (usize::BITS - (n - 1).leading_zeros());
        for row in &a.preparation.branches {
            assert_eq!(row.preparation.valid_states(), (n * (n + 1) / 2) as u64);
            assert_eq!(row.preparation.index_bits(), expected_bits);
        }
        assert_eq!(
            a.preparation.branches[1].probability.to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            a.preparation.branches[1]
                .weighted_bound
                .as_hartree()
                .to_bits(),
            0.0_f64.to_bits()
        );
        if n == 5 {
            assert!(
                !a.preparation.branches[0]
                    .preparation
                    .exact_target_reachable()
            );
            assert!(a.preparation.bound.as_hartree() > 0.02);
        }
    }
}

#[test]
fn df_empty_padding_is_invariant_and_nonempty_zero_spectra_are_not_discarded() {
    let ctx = Ctx::new();
    let angles = AngleBits {
        root: 8,
        conditional: 7,
    };
    let a = uniform_encoding::double(
        &ctx,
        &matrix(),
        &summary(vec![vec![0.2, -0.7], vec![0.0]]),
        4,
        angles,
    )
    .unwrap();
    let b = uniform_encoding::double(
        &ctx,
        &matrix(),
        &summary(vec![vec![], vec![0.2, -0.7], vec![], vec![0.0], vec![]]),
        4,
        angles,
    )
    .unwrap();
    assert_eq!(a.coefficients.root_labels, [0, 1, 2]);
    assert_eq!(b.coefficients.root_labels, [0, 2, 4]);
    assert_eq!(a.preparation.root, b.preparation.root);
    assert_eq!(a.preparation.branches, b.preparation.branches);
    assert_eq!(
        a.bound.as_hartree().to_bits(),
        b.bound.as_hartree().to_bits()
    );
    assert_eq!(b.preparation.branches[2].preparation.valid_states(), 1);
    assert_eq!(
        b.preparation.branches[2].probability.to_bits(),
        0.0_f64.to_bits()
    );
    let empty =
        uniform_encoding::double(&ctx, &matrix(), &summary(vec![vec![]]), 64, angles).unwrap();
    assert_eq!(empty.preparation.root.index_bits(), 0);
    assert!(empty.preparation.root.angle().is_none());
}

#[test]
fn invalid_widths_shapes_summaries_and_workspace_overflow_are_refused() {
    let ctx = Ctx::new();
    let factors = summary(vec![vec![0.3]]);
    for angles in [
        AngleBits {
            root: 0,
            conditional: 8,
        },
        AngleBits {
            root: 8,
            conditional: 65,
        },
    ] {
        assert!(uniform_encoding::single(&ctx, &matrix(), &[], 8, angles).is_err());
        assert!(uniform_encoding::double(&ctx, &matrix(), &factors, 8, angles).is_err());
    }
    let angles = AngleBits {
        root: 8,
        conditional: 8,
    };
    assert!(uniform_encoding::single(&ctx, &matrix(), &[Matrix::identity(3)], 8, angles).is_err());
    assert!(
        uniform_encoding::double(
            &ctx,
            &matrix(),
            &DoubleFactors { rank: 2, ..factors },
            8,
            angles
        )
        .is_err()
    );
    assert!(uniform_encoding::single(&ctx, &matrix(), &[], 0, angles).is_err());
    for (n, factors) in [(0, 0), (usize::MAX, 0), (1, usize::MAX)] {
        assert!(uniform_encoding::single_workspace_bytes(n, factors).is_err());
        assert!(uniform_encoding::double_workspace_bytes(n, factors).is_err());
    }
}

#[test]
fn memory_admission_reservation_release_and_live_cancellation() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Cancel {
        ctx: Ctx,
        seen: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, _: &Progress) {
            // Three coefficient rows finish, then cancel in uniform composition.
            if self.seen.fetch_add(1, Ordering::SeqCst) == 3 {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let t = matrix();
    let vectors = vec![matrix(), matrix()];
    let factors = summary(vec![vec![0.2, 0.4], vec![0.3]]);
    let angles = AngleBits {
        root: 8,
        conditional: 8,
    };
    for df in [false, true] {
        let bytes = if df {
            uniform_encoding::double_workspace_bytes(2, 2)
        } else {
            uniform_encoding::single_workspace_bytes(2, 2)
        }
        .unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        if df {
            let a = uniform_encoding::double(&ctx, &t, &factors, 8, angles).unwrap();
            assert!(ctx.memory().used() <= bytes);
            drop(a);
        } else {
            let a = uniform_encoding::single(&ctx, &t, &vectors, 8, angles).unwrap();
            assert!(ctx.memory().used() <= bytes);
            drop(a);
        }
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        let result = if df {
            uniform_encoding::double(&short, &t, &factors, 8, angles).map(|_| ())
        } else {
            uniform_encoding::single(&short, &t, &vectors, 8, angles).map(|_| ())
        };
        assert!(matches!(result, Err(QError::MemoryExceeded { .. })));
        assert_eq!(short.memory().used(), 0);
        let base = Ctx::new();
        let cancelled = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            seen: AtomicUsize::new(0),
        }));
        let result = if df {
            uniform_encoding::double(&cancelled, &t, &factors, 8, angles).map(|_| ())
        } else {
            uniform_encoding::single(&cancelled, &t, &vectors, 8, angles).map(|_| ())
        };
        assert!(matches!(result, Err(QError::Cancelled { .. })));
        assert_eq!(cancelled.memory().used(), 0);
    }
    // Exercise retained allocations above the manager's 1 MiB threshold.
    // The small admission/cancellation fixtures above intentionally stay small.
    let count = 8192;
    let t = Matrix::identity(1);
    let vectors = vec![Matrix::zeros(1, 1); count];
    let factors = summary(vec![vec![0.0]; count]);
    let sf_bytes = uniform_encoding::single_workspace_bytes(1, count).unwrap();
    let ctx = Ctx::new().with_memory_limit(sf_bytes);
    let a = uniform_encoding::single(&ctx, &t, &vectors, 1, angles).unwrap();
    assert!(ctx.memory().used() >= (1 << 20));
    assert!(ctx.memory().used() <= sf_bytes);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    let df_bytes = uniform_encoding::double_workspace_bytes(1, count).unwrap();
    let ctx = Ctx::new().with_memory_limit(df_bytes);
    let a = uniform_encoding::double(&ctx, &t, &factors, 1, angles).unwrap();
    assert!(ctx.memory().used() >= (1 << 20));
    assert!(ctx.memory().used() <= df_bytes);
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
}
