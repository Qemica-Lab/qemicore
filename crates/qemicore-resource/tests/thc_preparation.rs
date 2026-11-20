//! Predeclared gate slack 3e-13, full-Fock bound slack 2e-12 Ha;
//! feasible fine-width combined error <1e-12 Ha. No external circuit engine.
#[path = "thc_preparation/oracle.rs"]
mod oracle;

use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_resource::{
    encoding::{
        BlockEncoding, Inputs, PrecisionSettings, TensorHypercontraction,
        thc::{
            preparation::{self, Analysis, Layout},
            rotation,
        },
    },
    thc,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};
use std::sync::Arc;

fn bits(width: u32) -> PrecisionSettings {
    PrecisionSettings {
        coefficient_bits: width,
        rotation_bits: width.max(3),
    }
}
fn h(n: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        out.set(i, i, -0.8 + 0.21 * i as f64);
        for j in 0..i {
            out.set(i, j, 0.13);
            out.set(j, i, 0.13);
        }
    }
    out
}
fn fit(ctx: &Ctx, n: usize, rank: usize) -> thc::Factorization<'_> {
    let initial = if n == 2 && rank == 2 {
        Matrix::from_col_major(2, 2, vec![1.0, 0.0, 0.6, 0.8]).unwrap()
    } else {
        thc::pair_leaves(ctx, n, rank).unwrap()
    };
    thc::fit_thc(
        ctx,
        // Keep the one-body spectrum negative while retaining positive pair
        // weights: the unscaled source accidentally made one fixture all-positive.
        &[
            Matrix::zeros(n, n).axpy(0.2, &h(n)).unwrap(),
            Matrix::zeros(n, n)
                .axpy(0.15, &Matrix::identity(n))
                .unwrap(),
        ],
        &initial,
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap()
}
fn prepared(a: &Analysis<'_>) -> Matrix<f64> {
    let finite = oracle::operator(a, true);
    Matrix::zeros(finite.rows(), finite.cols())
        .axpy(a.success_probability, &finite)
        .unwrap()
        .axpy(
            a.failure_identity.as_hartree(),
            &Matrix::identity(finite.rows()),
        )
        .unwrap()
}
fn check(ctx: &Ctx, a: &Analysis<'_>) {
    let finite = oracle::operator(a, true);
    let actual = prepared(a);
    for (reference, bound) in [
        (finite, a.preparation_bound.as_hartree()),
        (oracle::operator(a, false), a.bound.as_hartree()),
    ] {
        for x in eigh(ctx, &actual.axpy(-1.0, &reference).unwrap())
            .unwrap()
            .0
        {
            assert!(x.abs() <= bound + 2e-12, "{x} > {bound}");
        }
        for (x, y) in eigh(ctx, &actual)
            .unwrap()
            .0
            .iter()
            .zip(eigh(ctx, &reference).unwrap().0)
        {
            assert!((x - y).abs() <= bound + 2e-12);
        }
    }
    assert_eq!(
        a.bound.as_hartree().to_bits(),
        (a.reference.bound.as_hartree() + a.preparation_bound.as_hartree()).to_bits()
    );
    for (b, original) in a.branches.iter().zip(&a.reference.coefficients.branches) {
        assert_eq!(b.label, original.label);
        assert_eq!(
            b.finite_weight.as_hartree().to_bits(),
            original.encoded.to_bits()
        );
        assert_eq!(
            b.success_weight.as_hartree().to_bits(),
            (a.success_probability * original.encoded).to_bits()
        );
    }
    oracle::replay(a);
    if a.reference.coefficients.coefficient_bits <= 10 {
        let raw = oracle::gate_operator(a);
        for (x, y) in raw.as_slice().iter().zip(actual.as_slice()) {
            assert!((x - y).abs() < 2e-12);
        }
    }
}

#[test]
fn padded_layout_has_a_bijective_native_alias_permutation() {
    for n in 2..=9 {
        for rank in n..=12 {
            let layout = Layout::new(n, rank).unwrap();
            let side = 1 << layout.register_bits();
            let labels = oracle::labels(n, rank);
            let mut rows = Vec::new();
            for (i, expected) in labels.into_iter().enumerate() {
                assert_eq!(layout.row(i / side, i % side), expected);
                if let Some((row, _)) = expected {
                    rows.push(row);
                }
            }
            rows.sort_unstable();
            assert_eq!(rows, (0..layout.entries()).collect::<Vec<_>>());
            assert_eq!(layout.row(usize::MAX, usize::MAX), None);
        }
    }
    for (n, m) in [(0, 0), (1, 2), (3, 2), (2, usize::MAX), (2, 1 << 26)] {
        assert!(Layout::new(n, m).is_err());
    }
    if usize::BITS >= 64 {
        assert_eq!(Layout::new(2, (1 << 26) - 1).unwrap().index_bits(), 52);
    }
}

#[test]
fn gate_compression_and_all_fock_bounds_keep_failure_identity_and_scalar_parts() {
    let ctx = Ctx::new();
    oracle::hermitian_extension();
    for (n, rank) in [(2, 2), (2, 3), (3, 4), (3, 5)] {
        let f = fit(&ctx, n, rank);
        for width in [3, 7, 64] {
            let a = preparation::analyze(&ctx, &h(n), &f, 0.001, bits(width), width).unwrap();
            let old = rotation::analyze(&ctx, &h(n), &f, 0.001, bits(width)).unwrap();
            assert_eq!(a.reference.coefficients.cost, old.coefficients.cost);
            assert_eq!(a.reference.coefficients.lambda, old.coefficients.lambda);
            assert_eq!(
                a.reference.coefficients.electronic_offset,
                old.coefficients.electronic_offset
            );
            assert_eq!(
                a.reference.coefficients.one_body_trace,
                old.coefficients.one_body_trace
            );
            assert_eq!(
                a.reference.coefficients.factor_centering,
                old.coefficients.factor_centering
            );
            assert!(
                a.reference
                    .coefficients
                    .branches
                    .iter()
                    .any(|b| b.ideal < 0.0)
            );
            if width >= 7 {
                let branches = &a.reference.coefficients.branches;
                assert!(branches.iter().any(|b| b.encoded > 0.0));
                assert!(branches.iter().any(|b| b.encoded < 0.0));
            }
            assert_eq!(a.cost.rotation_bits, width);
            check(&ctx, &a);
            if width == 64 {
                if a.preparation.exact_target_reachable() {
                    assert!(a.bound.as_hartree() < 1e-12);
                } else {
                    let r = a.layout.entries() as f64 / (1_u64 << a.layout.index_bits()) as f64;
                    let expected = (1.0 - r) * (1.0 - 4.0 * r).powi(2);
                    assert!((a.preparation.failure_probability() - expected).abs() < 3e-13);
                    assert!(a.preparation_bound.as_hartree() > 0.001);
                }
            }
        }
    }
}

#[test]
fn explicit_cost_matches_reference_when_widths_match_and_accounts_for_wide_adders() {
    for (n, rank, beta, lambda) in [(108, 350, 16, 306.3), (152, 450, 20, 1201.5)] {
        let inputs = Inputs {
            spin_orbitals: n,
            lambda,
            precision: 0.001,
            coefficient_bits: 10,
        };
        let encoding = TensorHypercontraction {
            rank,
            rotation_bits: beta,
        };
        let old = encoding.cost(&inputs).unwrap();
        let explicit = preparation::cost(encoding, &inputs, old.rotation_bits).unwrap();
        assert_eq!(old.toffolis, explicit.toffolis);
        assert_eq!(old.logical_qubits, explicit.logical_qubits);
        assert_eq!(old.steps, explicit.steps);
        assert_ne!(old.model, explicit.model);
    }
    let encoding = TensorHypercontraction {
        rank: 2,
        rotation_bits: 3,
    };
    let inputs = Inputs {
        spin_orbitals: 4,
        lambda: 2.0,
        precision: 0.001,
        coefficient_bits: 3,
    };
    let small = preparation::cost(encoding, &inputs, 3).unwrap();
    let wide = preparation::cost(encoding, &inputs, 64).unwrap();
    assert_eq!(wide.toffolis_per_step - small.toffolis_per_step, 4 * 61);
    assert_eq!(wide.logical_qubits - small.logical_qubits, 107);
    assert_eq!(wide.steps, small.steps);
    assert_eq!(wide.toffolis, wide.steps * wide.toffolis_per_step);
    // Steps and per-step counts individually fit the exact-count domain,
    // but their product exceeds u64 and must not be rounded or saturated.
    assert!(
        preparation::cost(
            TensorHypercontraction {
                rank: 350,
                rotation_bits: 16
            },
            &Inputs {
                spin_orbitals: 108,
                lambda: 2e12,
                precision: 0.001,
                coefficient_bits: 10
            },
            64,
        )
        .is_err()
    );
    for width in [0, 1, 2, 65, u32::MAX] {
        assert!(preparation::cost(encoding, &inputs, width).is_err());
    }
    for bad in [
        Inputs {
            lambda: f64::NAN,
            ..inputs
        },
        Inputs {
            precision: 1e-300,
            ..inputs
        },
        Inputs {
            spin_orbitals: 5,
            ..inputs
        },
        Inputs {
            coefficient_bits: 65,
            ..inputs
        },
    ] {
        assert!(preparation::cost(encoding, &bad, 3).is_err());
    }
}

#[test]
fn transported_and_projected_zero_leaves_keep_their_labels() {
    let ctx = Ctx::new();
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
    let a = preparation::analyze_transformed(&ctx, &h(2), &view, 0.001, bits(3), 3).unwrap();
    assert_eq!(a.reference.leaves[2].encoded, [1.0, 0.0]);
    assert_eq!(a.branches.len(), 8);
    check(&ctx, &a);
    let f = fit(&ctx, 2, 2);
    let frame = Matrix::from_col_major(2, 2, vec![0.6, 0.8, -0.8, 0.6]).unwrap();
    let view = f.transform(&ctx, &frame).unwrap();
    let target = frame
        .transpose()
        .matmul(&h(2))
        .unwrap()
        .matmul(&frame)
        .unwrap();
    check(
        &ctx,
        &preparation::analyze_transformed(&ctx, &target, &view, 0.001, bits(3), 7).unwrap(),
    );
}

#[test]
fn full_envelope_remains_charged_until_drop_and_rejects_short_or_occupied_memory() {
    let owner = Ctx::new();
    let f = fit(&owner, 2, 2);
    let bytes = preparation::workspace_bytes(2, 2).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let a = preparation::analyze(&ctx, &h(2), &f, 0.001, bits(3), 3).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        preparation::analyze(&ctx, &h(2), &f, 0.001, bits(3), 3)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(a);
    assert_eq!(ctx.memory().used(), 0);
    for occupied in [false, true] {
        let ctx = Ctx::new().with_memory_limit(if occupied { bytes } else { bytes - 1 });
        let held = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            preparation::analyze(&ctx, &h(2), &f, 0.001, bits(3), 3)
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
fn cancellation_and_invalid_inputs_release_every_reservation() {
    let owner = Ctx::new();
    let f = fit(&owner, 2, 2);
    for (stage, fraction) in [
        ("", -1.0),
        ("thc/coefficients", 0.5),
        ("thc/rotations", 0.5),
        ("thc/preparation", 0.0),
        ("thc/preparation", 0.5),
        ("thc/preparation", 1.0),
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
            preparation::analyze(&ctx, &h(2), &f, 0.001, bits(3), 3)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    for (settings, width) in [(bits(0), 3), (bits(65), 3), (bits(3), 2), (bits(3), 65)] {
        assert!(preparation::analyze(&ctx, &h(2), &f, 0.001, settings, width).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(preparation::analyze(&ctx, &h(3), &f, 0.001, bits(3), 3).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_witness_is_repeatable() {
    let ctx = Ctx::new();
    let f = fit(&ctx, 2, 2);
    let a = preparation::analyze(&ctx, &h(2), &f, 0.001, bits(7), 7).unwrap();
    let b = preparation::analyze(&ctx, &h(2), &f, 0.001, bits(7), 7).unwrap();
    assert_eq!(witness(&a), witness(&b));
    println!("THC_PREPARATION_WITNESS {}", witness(&a));
}

fn witness(a: &Analysis<'_>) -> String {
    let r = &a.reference;
    let c = &r.coefficients;
    format!(
        "{:?}",
        (
            (
                a.layout,
                a.preparation,
                a.success_probability,
                &a.branches,
                a.failure_identity,
                a.preparation_bound,
                a.bound,
                &a.cost
            ),
            (
                r.rotation_bits,
                &r.one_body,
                &r.leaves,
                &r.branches,
                r.rotation_bound,
                r.bound
            ),
            (
                c.lambda,
                c.electronic_offset,
                c.one_body_trace,
                c.factor_centering,
                &c.cost,
                &c.one_body_orbitals,
                &c.leaf_orbitals
            ),
            (
                &c.branches,
                &c.rows,
                &c.counts,
                c.denominator,
                c.coefficient_bits,
                c.probability_l1,
                c.bound
            ),
        )
    )
}
