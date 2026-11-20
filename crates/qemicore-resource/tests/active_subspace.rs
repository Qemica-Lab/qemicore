//! Original exact/analytic and independent eigensolver checks, no chemistry engine.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::ConfidenceBasis,
};
use qemicore_resource::budget::active_subspace::{self, Evidence, run as analyze};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

fn matrix(rows: &[&[f64]]) -> Matrix<f64> {
    let n = rows.len();
    let mut h = Matrix::square(n);
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            h.set(i, j, v);
        }
    }
    h
}
fn pair(a: f64, b: f64, c: f64) -> Matrix<f64> {
    matrix(&[&[a, b], &[b, c]])
}
fn bound(h: &Matrix<f64>, p: &[usize], c: &[f64]) -> Evidence {
    let ctx = Ctx::new().with_memory_limit(active_subspace::workspace_bytes(h.rows()).unwrap());
    let result = analyze(&ctx, h, p, c).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert!(result.loss_upper_ha().is_finite() && result.loss_upper_ha() >= 0.);
    result
}

#[test]
fn sharp_two_state_bound_includes_exact_loss_and_has_one_sided_semantics() {
    // Eigenvalues of [[0,2],[2,3]] are exactly -1 and 4.
    let r = bound(&pair(0., 2., 3.), &[0], &[1.]);
    assert!(r.loss_upper_ha() >= 1. && r.loss_upper_ha() < 1. + 1e-13);
    assert!(r.coupling_norm_upper_ha() >= 2.);
    assert!(r.complement_lower_ha().unwrap() <= 3.);
    assert_eq!(r.dimension(), 2);
    assert_eq!(r.selected_dimension(), 1);
    let term = r.term();
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(term.minus.to_bits(), r.loss_upper_ha().to_bits());
    assert_eq!(term.plus.to_bits(), 0_f64.to_bits());
    assert!(term.coverage.is_none() && term.calibration.is_none());
    assert!(
        term.source
            .unwrap()
            .contains("not the trial Rayleigh quotient")
    );
}

#[test]
fn uncoupled_lower_excluded_state_cannot_be_mistaken_for_zero_error() {
    let r = bound(&pair(2., 0., -3.), &[0], &[7.]);
    assert!(r.loss_upper_ha() >= 5. && r.loss_upper_ha() < 5. + 1e-12);
    assert_eq!(r.coupling_norm_upper_ha().to_bits(), 0_f64.to_bits());
    let safe = bound(&pair(-3., 0., 2.), &[0], &[-7.]);
    assert_eq!(safe.loss_upper_ha().to_bits(), 0_f64.to_bits());
    // Zero complement diagonals do not imply a nonnegative complement.
    let off_diagonal = matrix(&[&[0., 0., 0.], &[0., 0., 2.], &[0., 2., 0.]]);
    let r = bound(&off_diagonal, &[0], &[1.]);
    assert!(r.loss_upper_ha() >= 2. && r.loss_upper_ha() < 2. + 1e-13);
}

#[test]
fn full_space_and_zero_operator_have_exact_zero_truncation_for_any_trial() {
    let h = matrix(&[&[1., 2., 3.], &[2., -7., 4.], &[3., 4., 9.]]);
    let r = bound(&h, &[0, 1, 2], &[1., 0., 0.]);
    assert_eq!(r.loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert!(r.complement_lower_ha().is_none());
    assert!(r.trial_energy_upper_ha() >= 1.);
    let zero = bound(&Matrix::square(5), &[1, 3], &[1., -2.]);
    assert_eq!(zero.loss_upper_ha().to_bits(), 0_f64.to_bits());
    assert_eq!(zero.trial_energy_upper_ha().to_bits(), 0_f64.to_bits());
}

#[test]
fn arbitrary_trial_need_not_be_a_ground_root_or_even_an_eigenvector() {
    let h = matrix(&[&[-2., 0., 0.], &[0., 5., 1.], &[0., 1., 8.]]);
    for c in [[0., 1.], [1., 2.], [1., 0.]] {
        let r = bound(&h, &[0, 1], &c);
        assert!(r.trial_energy_upper_ha() >= -2.);
        assert!(r.loss_upper_ha() >= 0.);
    }
    // An excited-space trial must not be trusted as the actual active energy.
    let r = bound(&h, &[0, 1], &[0., 1.]);
    assert!(r.trial_energy_upper_ha() >= 5.);
}

#[test]
fn complement_off_diagonals_and_coupling_norms_cover_dense_reference_spectra() {
    let ctx = Ctx::new();
    for n in 2..=9 {
        for seed in 0..7 {
            let mut h = Matrix::square(n);
            for j in 0..n {
                for i in 0..=j {
                    let x = (((i + 1) * (j + 3) + seed * 7) % 19) as f64 / 8. - 1.;
                    h.set(i, j, x);
                    h.set(j, i, x);
                }
            }
            let selected: Vec<_> = (0..n).step_by(2).collect();
            let mut a = Matrix::square(selected.len());
            for (i, &p) in selected.iter().enumerate() {
                for (j, &q) in selected.iter().enumerate() {
                    a.set(i, j, h.get(p, q));
                }
            }
            let (ea, ca) = linalg::eigh(&ctx, &a).unwrap();
            let (eh, _) = linalg::eigh(&ctx, &h).unwrap();
            let trial: Vec<_> = (0..selected.len()).map(|i| ca.get(i, 0)).collect();
            let r = bound(&h, &selected, &trial);
            let measured = ea[0] - eh[0];
            assert!(
                measured >= -1e-12 && measured <= r.loss_upper_ha() + 1e-12,
                "n={n}, seed={seed}: {measured}, {r:?}"
            );
            // The eigensolver is only an independent numerical oracle here;
            // exact enclosure arithmetic has separate integer-rational tests.
        }
    }
}

#[test]
fn common_shift_and_noncontiguous_permutation_preserve_the_physical_bound() {
    let h = matrix(&[&[0., 0., 2.], &[0., 20., 0.], &[2., 0., 3.]]);
    let r = bound(&h, &[0, 1], &[1., 0.]);
    let permuted = matrix(&[&[3., 2., 0.], &[2., 0., 0.], &[0., 0., 20.]]);
    let p = bound(&permuted, &[1, 2], &[-1., 0.]);
    assert!((r.loss_upper_ha() - p.loss_upper_ha()).abs() < 1e-12);
    for shift in [-1000., 1000.] {
        let mut shifted = h.clone();
        for i in 0..3 {
            shifted.set(i, i, h.get(i, i) + shift);
        }
        let x = bound(&shifted, &[0, 1], &[1., 0.]);
        assert!(x.loss_upper_ha() >= 1. && (x.loss_upper_ha() - r.loss_upper_ha()).abs() < 1e-8);
    }
    // The common energy origin must not destroy the usable loss enclosure.
    for shift in [-1e200, 1e200] {
        let r = bound(&pair(shift, 2., shift), &[0], &[1.]);
        assert!(r.loss_upper_ha() >= 2. && r.loss_upper_ha() < 2. + 1e-13);
    }
}

#[test]
fn enclosed_scaling_handles_tiny_large_and_subnormal_inputs() {
    for scale in [1e-200, 1e200, f64::from_bits(16)] {
        let r = bound(&pair(0., 2. * scale, 3. * scale), &[0], &[f64::MAX]);
        assert!(r.loss_upper_ha() >= scale);
        assert!(r.loss_upper_ha() <= 2. * scale, "{r:?}");
    }
    let tiny = bound(&pair(0., 1e-200, 1.), &[0], &[f64::from_bits(1)]);
    assert!(tiny.loss_upper_ha() > 0. && tiny.loss_upper_ha() < 1e-300);
    // Normalizing intermediate arithmetic must not allow an overflowing result.
    assert!(analyze(&Ctx::new(), &pair(f64::MAX, 0., -f64::MAX), &[0], &[1.]).is_err());
}

#[test]
fn all_shapes_values_and_exact_symmetry_are_checked_without_silent_averaging() {
    let ctx = Ctx::new();
    let h = pair(0., 1., 2.);
    for (p, c) in [
        (vec![], vec![]),
        (vec![0, 0], vec![1., 1.]),
        (vec![1, 0], vec![1., 1.]),
        (vec![2], vec![1.]),
        (vec![0], vec![]),
        (vec![0], vec![0.]),
        (vec![0], vec![f64::NAN]),
    ] {
        assert!(analyze(&ctx, &h, &p, &c).is_err());
    }
    for value in [1_f64.next_up(), f64::INFINITY, f64::NAN] {
        let mut bad = h.clone();
        bad.set(0, 1, value);
        assert!(analyze(&ctx, &bad, &[0], &[1.]).is_err());
    }
    assert!(analyze(&ctx, &Matrix::zeros(2, 3), &[0], &[1.]).is_err());
    assert!(active_subspace::workspace_bytes(0).is_err());
    assert!(active_subspace::workspace_bytes(4097).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn exact_short_occupied_and_every_cancellation_stage_release_scratch() {
    let h = pair(0., 2., 3.);
    let required = active_subspace::workspace_bytes(2).unwrap();
    for occupied in [true, false] {
        let ctx = Ctx::new().with_memory_limit(required - u64::from(!occupied));
        let owner = occupied.then(|| ctx.reserve_memory(1).unwrap());
        assert_eq!(
            analyze(&ctx, &h, &[0], &[1.]).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
    for stage in [
        "entry",
        "active_subspace_validate",
        "active_subspace_rayleigh",
        "active_subspace_complement",
        "active_subspace_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(required);
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            analyze(&live, &h, &[0], &[1.]).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn each_coupling_norm_enclosure_can_supply_the_tighter_bound() {
    let diagonal = matrix(&[
        &[0., 0., 2., 0.],
        &[0., 0., 0., 1.],
        &[2., 0., 3., 0.],
        &[0., 1., 0., 3.],
    ]);
    let r = bound(&diagonal, &[0, 1], &[1., 0.]);
    // sqrt(norm1*normInf)=2 is tighter than Frobenius=sqrt(5).
    assert!(r.coupling_norm_upper_ha() >= 2. && r.coupling_norm_upper_ha() < 2. + 1e-13);
    assert!(r.loss_upper_ha() >= 1. && r.loss_upper_ha() < 1. + 1e-13);
    let irregular = matrix(&[
        &[0., 0., 1., 1.],
        &[0., 0., 1., 0.],
        &[1., 1., 4., 0.],
        &[1., 0., 0., 4.],
    ]);
    let r = bound(&irregular, &[0, 1], &[1., 0.]);
    // Frobenius=sqrt(3) is tighter than sqrt(norm1*normInf)=2.
    let b = r.coupling_norm_upper_ha();
    assert!(b * b >= 3. && b < 1.733);
}

#[test]
fn complete_scalar_evidence_is_identical_with_one_two_and_eight_workers() {
    let expected = bound(&pair(0., 2., 3.), &[0], &[1.]);
    let fingerprint = |r: Evidence| {
        qemicore_common::hash::content_hash(
            &(
                r.dimension(),
                r.selected_dimension(),
                r.trial_energy_upper_ha().to_bits(),
                r.complement_lower_ha().map(f64::to_bits),
                r.coupling_norm_upper_ha().to_bits(),
                r.loss_upper_ha().to_bits(),
            ),
            "test-active-subspace-evidence/1",
        )
        .unwrap()
        .to_hex()
    };
    for workers in [1, 2, 8] {
        let threads: Vec<_> = (0..workers)
            .map(|_| std::thread::spawn(|| bound(&pair(0., 2., 3.), &[0], &[1.])))
            .collect();
        for worker in threads {
            let actual = worker.join().unwrap();
            assert_eq!(actual, expected);
            assert_eq!(fingerprint(actual), fingerprint(expected));
        }
    }
    eprintln!("active subspace evidence: {expected:?}");
    eprintln!("active subspace bit witness: {}", fingerprint(expected));
}
