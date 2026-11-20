//! Independent full-Fock-space THC coefficient tests, no external engine.
//! Predeclared gates: restoration/operator/eigenvalue comparisons 2e-12 Ha;
//! 64-bit coefficient error < 1e-12 Ha. Tables, labels and worker bits exact.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    encoding::{
        self, PrecisionSettings,
        thc::precision::{self, Analysis, Label},
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};
use std::sync::Arc;

fn matrix(a: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, a.to_vec()).unwrap()
}

fn fit(ctx: &Ctx, rank: usize) -> thc::Factorization<'_> {
    thc::fit_thc(
        ctx,
        &[
            matrix([0.8, 0.2, 0.2, -0.3]),
            matrix([0.1, -0.3, -0.3, 0.7]),
        ],
        &thc::pair_leaves(ctx, 2, rank).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}

fn settings(bits: u32) -> PrecisionSettings {
    PrecisionSettings {
        coefficient_bits: bits,
        ..PrecisionSettings::default()
    }
}

fn centered_orbital(x: &[f64]) -> Matrix<f64> {
    let n = x.len();
    let mut projector = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            projector.set(p, q, x[p] * x[q]);
        }
    }
    let occupation = qemicore_ops::jordan_wigner::hamiltonian(&projector, &vec![0.0; n.pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    occupation
        .axpy(-1.0, &Matrix::identity(occupation.rows()))
        .unwrap()
}

fn operator(a: &Analysis<'_>, finite: bool) -> Matrix<f64> {
    let n = a.one_body_orbitals.rows();
    let dimension = 1 << (2 * n);
    let leaves: Vec<_> = (0..a.leaf_orbitals.cols())
        .map(|mu| centered_orbital(a.leaf_orbitals.column(mu)))
        .collect();
    let mut out = Matrix::zeros(dimension, dimension);
    for b in &a.branches {
        let selected = match b.label {
            Label::OneBody(p) => centered_orbital(a.one_body_orbitals.column(p)),
            Label::Pair(mu, nu) => Matrix::zeros(dimension, dimension)
                .axpy(0.5, &leaves[mu].matmul(&leaves[nu]).unwrap())
                .unwrap()
                .axpy(0.5, &leaves[nu].matmul(&leaves[mu]).unwrap())
                .unwrap(),
        };
        out = out
            .axpy(if finite { b.encoded } else { b.ideal }, &selected)
            .unwrap();
    }
    out.axpy(
        a.electronic_offset.as_hartree(),
        &Matrix::identity(dimension),
    )
    .unwrap()
}

// Direct four-index reconstruction solely for this tiny independent oracle.
fn reference(h: &Matrix<f64>, x: &Matrix<f64>, z: &Matrix<f64>) -> Matrix<f64> {
    let n = h.rows();
    let mut eri = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    for mu in 0..x.cols() {
                        for nu in 0..x.cols() {
                            eri[((p * n + q) * n + r) * n + s] += x.get(p, mu)
                                * x.get(q, mu)
                                * z.get(mu, nu)
                                * x.get(r, nu)
                                * x.get(s, nu);
                        }
                    }
                }
            }
        }
    }
    qemicore_ops::jordan_wigner::hamiltonian(h, &eri)
        .unwrap()
        .to_matrix()
        .unwrap()
}

fn check_operator(ctx: &Ctx, a: &Analysis<'_>, want: &Matrix<f64>) {
    let ideal = operator(a, false);
    let actual = operator(a, true);
    for (x, y) in ideal.as_slice().iter().zip(want.as_slice()) {
        assert!((x - y).abs() < 2e-12, "ideal restoration: {x} != {y}");
    }
    // Hermiticity is essential for the eigenvalue conclusion, not optional.
    for i in 0..actual.rows() {
        for j in 0..actual.cols() {
            assert!((actual.get(i, j) - actual.get(j, i)).abs() < 2e-12);
        }
    }
    let error = actual.axpy(-1.0, want).unwrap();
    for e in eigh(ctx, &error).unwrap().0 {
        assert!(
            e.abs() <= a.bound.as_hartree() + 2e-12,
            "{e} > {}",
            a.bound.as_hartree()
        );
    }
    for (e, f) in eigh(ctx, &actual)
        .unwrap()
        .0
        .iter()
        .zip(eigh(ctx, want).unwrap().0)
    {
        assert!((e - f).abs() <= a.bound.as_hartree() + 2e-12);
    }
    if a.coefficient_bits == 64 {
        assert!(a.bound.as_hartree() < 1e-12);
    }
}

fn check_sampler(a: &Analysis<'_>) {
    let mut counts = vec![0_u128; a.rows.len()];
    let slots = 1_u128 << a.coefficient_bits;
    for (i, row) in a.rows.iter().enumerate() {
        assert!(row.alternate < counts.len());
        assert!(u128::from(row.keep) < slots);
        if a.coefficient_bits <= 8 {
            for sigma in 0..slots {
                counts[if sigma < u128::from(row.keep) {
                    i
                } else {
                    row.alternate
                }] += 1;
            }
        } else {
            counts[i] += u128::from(row.keep);
            counts[row.alternate] += slots - u128::from(row.keep);
        }
    }
    assert_eq!(counts, a.counts);
    assert_eq!(counts.iter().sum::<u128>(), a.denominator);
    assert_eq!(a.denominator, slots * a.rows.len() as u128);
    let mut errors = Vec::new();
    for (b, count) in a.branches.iter().zip(counts) {
        let weight = (a.lambda.total() * (count as f64 / a.denominator as f64)).copysign(b.ideal);
        assert_eq!(weight.to_bits(), b.encoded.to_bits());
        assert_eq!((weight - b.ideal).abs().to_bits(), b.error.to_bits());
        errors.push(b.error);
    }
    assert_eq!(
        qemicore_tensor::reduce::sum(&errors).to_bits(),
        a.bound.as_hartree().to_bits()
    );
}

#[test]
fn nonorthogonal_signed_core_matches_all_fock_entries_and_bounds_eigenvalues() {
    let ctx = Ctx::new();
    let h = matrix([-0.81, 0.17, 0.17, -0.29]);
    for rank in [2, 3] {
        let f = fit(&ctx, rank);
        let want = reference(&h, f.leaves(), f.core());
        let mut coarse_bound = 0.0;
        for bits in [1, 2, 4, 10, 32, 64] {
            let a = precision::analyze(&ctx, &h, &f, 0.001, settings(bits)).unwrap();
            let legacy = encoding::thc::analyze(&ctx, &h, &f, 0.001, settings(bits)).unwrap();
            assert_eq!(a.lambda, legacy.lambda);
            assert_eq!(a.cost, legacy.cost);
            assert_eq!(
                a.one_body_trace.as_hartree().to_bits(),
                legacy.one_body_trace.to_bits()
            );
            assert_eq!(
                a.factor_centering.as_hartree().to_bits(),
                legacy.factor_centering.to_bits()
            );
            assert_eq!(
                a.electronic_offset.as_hartree().to_bits(),
                legacy.electronic_offset.to_bits()
            );
            assert_eq!(a.branches.len(), 2 + rank * (rank + 1) / 2);
            assert!(a.branches.iter().any(|b| b.ideal < 0.0));
            assert!(a.branches.iter().any(|b| b.ideal > 0.0));
            if rank == 3 {
                assert!(a.branches[2..].iter().any(|b| b.ideal < 0.0));
                let first = centered_orbital(a.leaf_orbitals.column(0));
                let third = centered_orbital(a.leaf_orbitals.column(2));
                let commutator = first
                    .matmul(&third)
                    .unwrap()
                    .axpy(-1.0, &third.matmul(&first).unwrap())
                    .unwrap();
                assert!(commutator.max_abs() > 0.1);
            }
            check_sampler(&a);
            check_operator(&ctx, &a, &want);
            if bits == 1 {
                coarse_bound = a.bound.as_hartree();
            }
            if bits == 64 {
                assert!(a.bound.as_hartree() < coarse_bound);
            }
        }
    }
}

#[test]
fn orthogonal_frame_transport_and_scaled_leaf_norms_restore_the_actual_operator() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 3);
    let h = matrix([-0.81, 0.17, 0.17, -0.29]);
    for frame in [matrix([0.6, 0.8, -0.8, 0.6]), matrix([1.2, 0.3, -0.2, 0.7])] {
        // Second case is an algebraic supplied-operator test, not a physical
        // orthonormal-frame accuracy claim for the original source Hamiltonian.
        let view = f.transform(&ctx, &frame).unwrap();
        let target_h = frame
            .transpose()
            .matmul(&h)
            .unwrap()
            .matmul(&frame)
            .unwrap();
        for bits in [1, 4, 64] {
            let a = precision::analyze_transformed(&ctx, &target_h, &view, 0.001, settings(bits))
                .unwrap();
            let legacy =
                encoding::thc::analyze_transformed(&ctx, &target_h, &view, 0.001, settings(bits))
                    .unwrap();
            assert_eq!(a.cost, legacy.cost);
            assert_eq!(a.lambda, legacy.lambda);
            check_sampler(&a);
            check_operator(&ctx, &a, &reference(&target_h, view.leaves(), view.core()));
        }
    }
}

#[test]
fn zero_projected_leaves_keep_costed_labels_and_use_unit_dummy_witnesses() {
    let ctx = Ctx::new();
    let mut w = Matrix::zeros(3, 3);
    for (i, v) in [0.7, -0.3, 0.2].into_iter().enumerate() {
        w.set(i, i, v);
    }
    let f = thc::fit_thc(
        &ctx,
        &[w],
        &Matrix::identity(3),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let frame = Matrix::from_col_major(3, 2, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let view = f.transform(&ctx, &frame).unwrap();
    let h = matrix([-0.8, 0.0, 0.0, 0.2]);
    for bits in [1, 10, 64] {
        let a = precision::analyze_transformed(&ctx, &h, &view, 0.001, settings(bits)).unwrap();
        assert_eq!(
            a.branches.iter().map(|b| b.label).collect::<Vec<_>>(),
            [
                Label::OneBody(0),
                Label::OneBody(1),
                Label::Pair(0, 0),
                Label::Pair(0, 1),
                Label::Pair(0, 2),
                Label::Pair(1, 1),
                Label::Pair(1, 2),
                Label::Pair(2, 2)
            ]
        );
        assert_eq!(a.leaf_orbitals.column(2), &[1.0, 0.0]);
        for i in [4, 6, 7] {
            assert_eq!(a.branches[i].ideal.abs().to_bits(), 0.0_f64.to_bits());
            assert_eq!(a.counts[i], 0);
        }
        check_sampler(&a);
        check_operator(&ctx, &a, &reference(&h, view.leaves(), view.core()));
    }
}

#[test]
fn one_body_only_and_zero_hamiltonian_have_explicit_domains() {
    let owner = Ctx::new();
    let f = thc::fit_thc(
        &owner,
        &[Matrix::zeros(2, 2)],
        &Matrix::identity(2),
        thc::Settings::default(),
    )
    .unwrap();
    let h = matrix([-0.7, 0.0, 0.0, 0.0]);
    let a = precision::analyze(&owner, &h, &f, 0.001, settings(1)).unwrap();
    assert_eq!(a.branches.len(), 5);
    assert_eq!(a.counts.iter().filter(|&&v| v != 0).count(), 1);
    check_operator(&owner, &a, &reference(&h, f.leaves(), f.core()));
    let ctx = Ctx::new();
    assert!(precision::analyze(&ctx, &Matrix::zeros(2, 2), &f, 0.001, settings(10)).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonzero_leaf_norm_underflow_is_not_treated_as_a_zero_label() {
    let owner = Ctx::new();
    let f = fit(&owner, 3);
    let frame = matrix([1e-200, 0.0, 0.0, 1e-200]);
    let view = f.transform(&owner, &frame).unwrap();
    assert!(view.leaves().as_slice().iter().any(|&v| v != 0.0));
    let ctx = Ctx::new();
    let error =
        precision::analyze_transformed(&ctx, &Matrix::identity(2), &view, 0.001, settings(10))
            .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("underflowed"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_retained_memory_envelopes_are_enforced() {
    let owner = Ctx::new();
    let f = fit(&owner, 3);
    let h = matrix([-0.8, 0.1, 0.1, -0.2]);
    let bytes = precision::workspace_bytes(2, 3).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let a = precision::analyze(&exact, &h, &f, 0.001, settings(10)).unwrap();
    assert_eq!(exact.memory().used(), bytes);
    assert_eq!(
        precision::analyze(&exact, &h, &f, 0.001, settings(10))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(a);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        precision::analyze(&short, &h, &f, 0.001, settings(10))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let occupied = Ctx::new().with_memory_limit(bytes + (1 << 20) - 1);
    let reservation = Reservation::new(&occupied, 1 << 20).unwrap();
    assert_eq!(
        precision::analyze(&occupied, &h, &f, 0.001, settings(10))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(occupied.memory().used(), 1 << 20);
    drop(reservation);
    assert_eq!(occupied.memory().used(), 0);
}

struct Cancel {
    ctx: Ctx,
    fraction: f64,
}
impl ProgressSink for Cancel {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("thc/coefficients")
            && event.fraction.is_some_and(|v| v >= self.fraction)
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_pair_and_final_cancellation_release_the_parent() {
    let owner = Ctx::new();
    let f = fit(&owner, 3);
    let h = matrix([-0.8, 0.1, 0.1, -0.2]);
    for fraction in [-1.0, 0.0, 0.25, 0.75, 1.0] {
        let base = Ctx::new();
        if fraction < 0.0 {
            base.cancel_token().cancel();
        }
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            fraction,
        }));
        assert_eq!(
            precision::analyze(&ctx, &h, &f, 0.001, settings(10))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_widths_matrices_precision_and_shapes_fail_without_output() {
    let owner = Ctx::new();
    let f = fit(&owner, 3);
    for (h, precision, bits) in [
        (Matrix::identity(2), 0.001, 0),
        (Matrix::identity(2), 0.001, 65),
        (Matrix::identity(2), 0.0, 10),
        (Matrix::identity(2), f64::NAN, 10),
        (Matrix::identity(3), 0.001, 10),
        (matrix([1.0, 0.1, 0.2, 0.3]), 0.001, 10),
        (matrix([f64::NAN, 0.0, 0.0, 1.0]), 0.001, 10),
        (matrix([f64::MAX, 0.0, 0.0, f64::MAX]), 0.001, 10),
    ] {
        let ctx = Ctx::new();
        assert!(precision::analyze(&ctx, &h, &f, precision, settings(bits)).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, m) in [
        (0, 0),
        (1, 3),
        (3, 2),
        (usize::MAX, usize::MAX),
        (2, usize::MAX),
    ] {
        assert!(precision::workspace_bytes(n, m).is_err());
    }
}

#[test]
fn deterministic_witness_fingerprint_covers_sampler_orbitals_and_cost() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 3);
    let h = matrix([-0.8, 0.1, 0.1, -0.2]);
    let a = precision::analyze(&ctx, &h, &f, 0.001, settings(4)).unwrap();
    let b = precision::analyze(&ctx, &h, &f, 0.001, settings(4)).unwrap();
    assert_eq!(a.branches, b.branches);
    assert_eq!(a.rows, b.rows);
    assert_eq!(a.counts, b.counts);
    assert_eq!(a.one_body_orbitals, b.one_body_orbitals);
    assert_eq!(a.leaf_orbitals, b.leaf_orbitals);
    assert_eq!(a.cost, b.cost);
    // Printed by the isolated 1/2/8-worker runs for an exact cross-run check.
    println!(
        "THC_PRECISION_WITNESS {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        a.branches,
        a.rows,
        a.counts,
        a.one_body_orbitals.as_slice(),
        a.leaf_orbitals.as_slice(),
        a.cost,
        a.lambda,
        a.bound
    );
}
