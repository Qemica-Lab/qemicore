//! Predeclared all-Fock operator/eigenvalue gates: bound + 2e-12 Ha;
//! complete coefficient/rotation bound at 64 bits <1e-12 Ha on these fixtures.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    encoding::{
        PrecisionSettings,
        thc::{
            precision,
            rotation::{self, Analysis, Orbital},
        },
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh, reduce};
use std::sync::Arc;

fn m(a: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, a.to_vec()).unwrap()
}

fn fit(ctx: &Ctx) -> thc::Factorization<'_> {
    thc::fit_thc(
        ctx,
        &[m([0.8, 0.2, 0.2, -0.3]), m([0.1, -0.3, -0.3, 0.7])],
        &thc::pair_leaves(ctx, 2, 3).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}

fn bits(coefficient_bits: u32, rotation_bits: u32) -> PrecisionSettings {
    PrecisionSettings {
        coefficient_bits,
        rotation_bits,
    }
}

fn centered(x: &[f64]) -> Matrix<f64> {
    let n = x.len();
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, x[i] * x[j]);
        }
    }
    let a = qemicore_ops::jordan_wigner::hamiltonian(&p, &vec![0.0; n.pow(4)])
        .unwrap()
        .to_matrix()
        .unwrap();
    a.axpy(-1.0, &Matrix::identity(a.rows())).unwrap()
}

// Independently reconstruct from the retained integer angle register, not from
// the production encoded-vector witness or a second call to givens::prepare.
fn vector(o: &Orbital, width: u32) -> Vec<f64> {
    let mut out = vec![0.0; o.ideal.len()];
    out[0] = 1.0;
    for (i, r) in o.rotations.iter().enumerate() {
        let angle = r.numerator as f64 / (1_u128 << width) as f64 * std::f64::consts::TAU;
        assert_eq!(angle.to_bits(), r.encoded_angle.to_bits());
        let (s, c) = angle.sin_cos();
        out[i + 1] = out[i] * s;
        out[i] *= c;
    }
    assert_eq!(out, o.encoded);
    out
}

fn operator(a: &Analysis<'_>, coefficients: bool, angles: bool) -> Matrix<f64> {
    let c = &a.coefficients;
    let n = c.one_body_orbitals.rows();
    let size = 1 << (2 * n);
    let orbital = |i: usize, leaf: bool| {
        if angles {
            centered(&vector(
                if leaf { &a.leaves[i] } else { &a.one_body[i] },
                a.rotation_bits,
            ))
        } else {
            centered(if leaf {
                c.leaf_orbitals.column(i)
            } else {
                c.one_body_orbitals.column(i)
            })
        }
    };
    let leaves: Vec<_> = (0..a.leaves.len()).map(|i| orbital(i, true)).collect();
    let mut out = Matrix::zeros(size, size);
    for b in &c.branches {
        let term = match b.label {
            precision::Label::OneBody(i) => orbital(i, false),
            precision::Label::Pair(i, j) => Matrix::zeros(size, size)
                .axpy(0.5, &leaves[i].matmul(&leaves[j]).unwrap())
                .unwrap()
                .axpy(0.5, &leaves[j].matmul(&leaves[i]).unwrap())
                .unwrap(),
        };
        out = out
            .axpy(if coefficients { b.encoded } else { b.ideal }, &term)
            .unwrap();
    }
    out.axpy(c.electronic_offset.as_hartree(), &Matrix::identity(size))
        .unwrap()
}

fn check(ctx: &Ctx, a: &Analysis<'_>) {
    let ideal = operator(a, false, false);
    let coefficient = operator(a, true, false);
    let actual = operator(a, true, true);
    for i in 0..actual.rows() {
        for j in 0..actual.cols() {
            assert!((actual.get(i, j) - actual.get(j, i)).abs() < 2e-12);
        }
    }
    for (reference, bound) in [
        (&ideal, a.bound.as_hartree()),
        (&coefficient, a.rotation_bound.as_hartree()),
    ] {
        for x in eigh(ctx, &actual.axpy(-1.0, reference).unwrap()).unwrap().0 {
            assert!(x.abs() <= bound + 2e-12, "operator {x}, bound {bound}");
        }
        for (x, y) in eigh(ctx, reference)
            .unwrap()
            .0
            .iter()
            .zip(eigh(ctx, &actual).unwrap().0)
        {
            assert!(
                (x - y).abs() <= bound + 2e-12,
                "eigenvalue {x} != {y}, bound {bound}"
            );
        }
    }
    let mut bounds = Vec::new();
    for (b, c) in a.branches.iter().zip(&a.coefficients.branches) {
        assert_eq!(b.label, c.label);
        assert_eq!(b.encoded_weight.as_hartree().to_bits(), c.encoded.to_bits());
        let expected = match b.label {
            precision::Label::OneBody(i) => 2.0 * a.one_body[i].projector_bound,
            precision::Label::Pair(i, j) => {
                (2.0 * a.leaves[i].projector_bound + 2.0 * a.leaves[j].projector_bound).min(2.0)
            }
        };
        assert_eq!(expected.to_bits(), b.operator_bound.to_bits());
        assert_eq!(
            (c.encoded.abs() * expected).to_bits(),
            b.bound.as_hartree().to_bits()
        );
        bounds.push(b.bound.as_hartree());
    }
    assert_eq!(
        reduce::sum(&bounds).to_bits(),
        a.rotation_bound.as_hartree().to_bits()
    );
    assert_eq!(
        (a.coefficients.bound.as_hartree() + a.rotation_bound.as_hartree()).to_bits(),
        a.bound.as_hartree().to_bits()
    );
    if a.rotation_bits == 64 && a.coefficients.coefficient_bits == 64 {
        assert!(a.bound.as_hartree() < 1e-12);
    }
}

#[test]
fn finite_signed_weights_and_noncommuting_pairs_bound_full_fock_operators() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let h = m([-0.81, 0.17, 0.17, -0.29]);
    for (cb, rb) in [(1, 3), (4, 7), (10, 16), (64, 64)] {
        let a = rotation::analyze(&ctx, &h, &f, 0.001, bits(cb, rb)).unwrap();
        let old = precision::analyze(&ctx, &h, &f, 0.001, bits(cb, rb)).unwrap();
        assert_eq!(a.coefficients.cost, old.cost);
        assert_eq!(a.coefficients.lambda, old.lambda);
        assert_eq!(a.coefficients.branches, old.branches);
        assert_eq!(a.coefficients.electronic_offset, old.electronic_offset);
        assert_eq!(a.coefficients.one_body_trace, old.one_body_trace);
        assert_eq!(a.coefficients.factor_centering, old.factor_centering);
        assert!(old.branches.iter().any(|b| b.encoded < 0.0));
        if cb == 1 {
            assert!(
                old.branches
                    .iter()
                    .any(|b| b.encoded.to_bits() != b.ideal.to_bits())
            );
        }
        if rb == 3 {
            assert!(a.rotation_bound.as_hartree() > 1e-6);
        }
        check(&ctx, &a);
    }
}

#[test]
fn independent_rounded_orbitals_need_not_form_an_orthogonal_basis() {
    let ctx = Ctx::new();
    // Prescribed orthogonal eigenvectors: the first two round at three bits
    // to (sqrt(1/2), 1/2, 1/2) and (sqrt(1/2), -sqrt(1/2), 0).
    // Their overlap is nonzero, unlike the accidental orthogonal rounding in
    // a generic trial matrix. Zero factors keep this eigenbasis prescribed.
    let mut h = Matrix::zeros(3, 3);
    for (eigenvalue, raw) in [
        (-0.7, [1.0, 1.0, 1.0]),
        (-0.3, [1.0, -1.0, 0.0]),
        (0.2, [1.0, 1.0, -2.0]),
    ] {
        let norm: f64 = raw.iter().map(|x| x * x).sum();
        for i in 0..3 {
            for j in 0..3 {
                h.set(i, j, h.get(i, j) + eigenvalue * raw[i] * raw[j] / norm);
            }
        }
    }
    let f = thc::fit_thc(
        &ctx,
        &[Matrix::zeros(3, 3)],
        &thc::pair_leaves(&ctx, 3, 6).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let a = rotation::analyze(&ctx, &h, &f, 0.001, bits(4, 3)).unwrap();
    let overlap = a
        .one_body
        .iter()
        .enumerate()
        .flat_map(|(i, x)| {
            a.one_body.iter().skip(i + 1).map(move |y| {
                x.encoded
                    .iter()
                    .zip(&y.encoded)
                    .map(|(p, q)| p * q)
                    .sum::<f64>()
                    .abs()
            })
        })
        .fold(0.0_f64, f64::max);
    assert!(
        overlap > 1e-4,
        "fixture must exercise nonorthogonal rounded eigenvectors: {overlap}"
    );
    check(&ctx, &a);
}

#[test]
fn transported_frames_and_projected_zero_leaves_keep_original_labels_and_offsets() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let h = m([-0.8, 0.11, 0.11, -0.2]);
    let frame = m([0.6, 0.8, -0.8, 0.6]);
    let view = f.transform(&ctx, &frame).unwrap();
    let target = frame
        .transpose()
        .matmul(&h)
        .unwrap()
        .matmul(&frame)
        .unwrap();
    let a = rotation::analyze_transformed(&ctx, &target, &view, 0.001, bits(4, 3)).unwrap();
    let old = precision::analyze_transformed(&ctx, &target, &view, 0.001, bits(4, 3)).unwrap();
    assert_eq!(a.coefficients.branches, old.branches);
    assert_eq!(a.coefficients.electronic_offset, old.electronic_offset);
    check(&ctx, &a);
    let f = thc::fit_thc(
        &ctx,
        &[Matrix::identity(3)],
        &Matrix::identity(3),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let frame = Matrix::from_col_major(3, 2, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
    let view = f.transform(&ctx, &frame).unwrap();
    let a = rotation::analyze_transformed(&ctx, &h, &view, 0.001, bits(1, 3)).unwrap();
    assert_eq!(a.leaves.len(), 3);
    assert_eq!(a.leaves[2].encoded, [1.0, 0.0]);
    assert_eq!(a.leaves[2].occupation_bound.to_bits(), 0.0_f64.to_bits());
    for b in &a.branches {
        if matches!(b.label, precision::Label::Pair(_, 2)) {
            assert_eq!(
                b.encoded_weight.as_hartree().abs().to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(b.bound.as_hartree().to_bits(), 0.0_f64.to_bits());
        }
    }
    check(&ctx, &a);
}

#[test]
fn entire_retained_envelope_is_charged_and_short_or_occupied_budgets_refuse() {
    let owner = Ctx::new();
    let f = fit(&owner);
    let h = m([-0.8, 0.1, 0.1, -0.2]);
    let bytes = rotation::workspace_bytes(2, 3).unwrap();
    assert!(bytes > precision::workspace_bytes(2, 3).unwrap() + (1 << 20));
    let exact = Ctx::new().with_memory_limit(bytes);
    let a = rotation::analyze(&exact, &h, &f, 0.001, bits(4, 8)).unwrap();
    assert_eq!(exact.memory().used(), bytes);
    assert_eq!(
        rotation::analyze(&exact, &h, &f, 0.001, bits(4, 8))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(a);
    assert_eq!(exact.memory().used(), 0);
    for occupied in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
        let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            rotation::analyze(&ctx, &h, &f, 0.001, bits(4, 8))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    fraction: f64,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage) && p.fraction.is_some_and(|x| x >= self.fraction) {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_entry_coefficient_orbital_pair_and_publication_releases_all_storage() {
    let owner = Ctx::new();
    let f = fit(&owner);
    let h = m([-0.8, 0.1, 0.1, -0.2]);
    for (stage, fraction) in [
        ("", -1.0),
        ("thc/coefficients", 0.5),
        ("thc/rotations", 0.0),
        ("thc/rotations/one-body", 0.5),
        ("thc/rotations/leaves", 0.5),
        ("thc/rotations", 0.5),
        ("thc/rotations", 1.0),
    ] {
        let base = Ctx::new();
        if fraction < 0.0 {
            base.cancel_token().cancel();
        }
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage,
            fraction,
        }));
        assert_eq!(
            rotation::analyze(&ctx, &h, &f, 0.001, bits(4, 8))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_settings_and_sources_fail_without_owned_output() {
    let owner = Ctx::new();
    let f = fit(&owner);
    for settings in [bits(0, 3), bits(65, 3), bits(10, 2), bits(10, 65)] {
        let ctx = Ctx::new();
        assert!(rotation::analyze(&ctx, &Matrix::identity(2), &f, 0.001, settings).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for (h, p) in [
        (Matrix::identity(3), 0.001),
        (m([f64::NAN, 0.0, 0.0, 0.1]), 0.001),
        (m([0.1, 0.2, 0.3, 0.4]), 0.001),
        (Matrix::identity(2), 0.0),
        (Matrix::identity(2), f64::NAN),
    ] {
        let ctx = Ctx::new();
        assert!(rotation::analyze(&ctx, &h, &f, p, bits(10, 8)).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for (n, rank) in [
        (0, 0),
        (1, 3),
        (3, 2),
        (usize::MAX, usize::MAX),
        (2, usize::MAX),
    ] {
        assert!(rotation::workspace_bytes(n, rank).is_err());
    }
}

#[test]
fn full_owned_witnesses_are_repeatable() {
    let ctx = Ctx::new();
    let f = fit(&ctx);
    let h = m([-0.8, 0.11, 0.11, -0.2]);
    let a = rotation::analyze(&ctx, &h, &f, 0.001, bits(4, 5)).unwrap();
    let b = rotation::analyze(&ctx, &h, &f, 0.001, bits(4, 5)).unwrap();
    assert_eq!(a.one_body, b.one_body);
    assert_eq!(a.leaves, b.leaves);
    assert_eq!(a.branches, b.branches);
    assert_eq!(a.bound, b.bound);
    println!(
        "THC_ROTATION_WITNESS {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        a.one_body,
        a.leaves,
        a.branches,
        a.coefficients.rows,
        a.coefficients.counts,
        a.coefficients.cost,
        a.bound
    );
}
