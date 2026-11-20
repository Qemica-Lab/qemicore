use super::{Convention, Ctx, Matrix, close, extended, fixture, settings, sites};
use qemicore_common::{
    QError,
    ctx::{Detail, Progress, ProgressSink},
    hash::content_hash,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn frame(ctx: &Ctx, convention: Convention) -> Matrix<f64> {
    let (mol, basis) = fixture::atom(11);
    let models = [fixture::potential(11)];
    let reference = extended::run_rohf(ctx, &mol, &basis, &sites(&models), settings(), convention)
        .unwrap()
        .result;
    assert!(reference.initial_orbitals_hash().is_none());
    reference.coefficients().clone()
}

#[test]
fn explicit_initial_frame_is_owned_hashed_and_does_not_change_default_identity() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::atom(11);
    let models = [fixture::potential(11)];
    let sites = sites(&models);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let original = extended::run_rohf(&ctx, &mol, &basis, &sites, settings(), convention)
            .unwrap()
            .result;
        assert!(original.initial_orbitals_hash().is_none());
        let energy = original.energy_total();
        let density = original.density_alpha().clone();
        let coefficients = original.coefficients().clone();
        drop(original);
        assert_eq!(ctx.memory().used(), 0);
        let expected = content_hash(
            &(
                coefficients.rows(),
                coefficients.cols(),
                coefficients.as_slice(),
            ),
            "model-rohf-initial-orbitals/1",
        )
        .unwrap()
        .to_string();
        let before = coefficients.clone();
        let seeded = {
            let temporary = coefficients.clone();
            extended::run_rohf_with_guess(
                &ctx,
                &mol,
                &basis,
                &sites,
                settings(),
                convention,
                &temporary,
            )
            .unwrap()
            .result
        };
        assert_eq!(seeded.initial_orbitals_hash(), Some(expected.as_str()));
        assert_eq!(seeded.convention(), convention);
        close(seeded.energy_total(), energy, 2e-10);
        assert!(seeded.density_alpha().axpy(-1., &density).unwrap().norm() < 1e-9);
        assert_eq!(coefficients, before);
        assert!(ctx.memory().used() >= 8 << 20);
        drop(seeded);
        assert_eq!(ctx.memory().used(), 0);
        let phase = coefficients.axpy(-2., &coefficients).unwrap();
        let rephased = extended::run_rohf_with_guess(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            convention,
            &phase,
        )
        .unwrap()
        .result;
        assert_ne!(rephased.initial_orbitals_hash(), Some(expected.as_str()));
        close(rephased.energy_total(), energy, 2e-10);
    }
    assert_eq!(ctx.memory().used(), 0);
}

struct CountScf(AtomicUsize);
impl ProgressSink for CountScf {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[test]
fn malformed_or_nonorthonormal_frames_are_refused_without_scf_or_owner_leaks() {
    let base = Ctx::new();
    let c = frame(&base, Convention::Roothaan);
    let (mol, basis) = fixture::atom(11);
    let models = [fixture::potential(11)];
    let sites = sites(&models);
    let counter = Arc::new(CountScf(AtomicUsize::new(0)));
    let ctx = base.with_progress(counter.clone());
    let mut rows = vec![
        Matrix::zeros(0, 0),
        Matrix::zeros(8, 7),
        Matrix::zeros(33, 33),
        Matrix::identity(7),
        Matrix::identity(8),
        Matrix::zeros(8, 8),
    ];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid = c.clone();
        invalid.set(0, 0, value);
        rows.push(invalid);
    }
    rows.push(c.axpy(1e-8, &c).unwrap()); // target-metric error exceeds 1e-8.
    for invalid in rows {
        let error = extended::run_rohf_with_guess(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Convention::Roothaan,
            &invalid,
        )
        .unwrap_err();
        assert!(
            matches!(error,QError::InvalidInput {ref field,..} if field=="scf.model.initial_orbitals"),
            "{error:?}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(counter.0.load(Ordering::SeqCst), 0);
}

#[test]
fn explicit_guess_refuses_projected_rank_and_preserves_resource_cancellation_contracts() {
    let ctx = Ctx::new();
    let c = frame(&ctx, Convention::Roothaan);
    let (mol, mut basis) = fixture::atom(11);
    let models = [fixture::potential(11)];
    let sites = sites(&models);
    basis.shells.push(basis.shells[0].clone());
    let error = extended::run_rohf_with_guess(
        &ctx,
        &mol,
        &basis,
        &sites,
        settings(),
        Convention::Roothaan,
        &Matrix::identity(9),
    )
    .unwrap_err();
    assert!(
        matches!(error,QError::InvalidInput {ref field,..} if field=="scf.model.initial_orbitals"),
        "{error:?}"
    );
    basis.shells.pop();
    let low = Ctx::new().with_memory_limit(1);
    assert_eq!(
        extended::run_rohf_with_guess(
            &low,
            &mol,
            &basis,
            &sites,
            settings(),
            Convention::Roothaan,
            &c
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let live = Ctx::new().with_memory_limit(128 << 20);
    let owner = live.reserve_memory((128 << 20) - 1).unwrap();
    assert_eq!(
        extended::run_rohf_with_guess(
            &live,
            &mol,
            &basis,
            &sites,
            settings(),
            Convention::Roothaan,
            &c
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(live.memory().used(), (128 << 20) - 1);
    drop(owner);
    assert_eq!(live.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        extended::run_rohf_with_guess(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings(),
            Convention::Roothaan,
            &c
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

struct CancelScf(Ctx);
impl ProgressSink for CancelScf {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn seeded_rohf_late_cancellation_releases_the_retained_reference() {
    let ctx = Ctx::new();
    let c = frame(&ctx, Convention::Roothaan);
    let (mol, basis) = fixture::atom(11);
    let models = [fixture::potential(11)];
    let ctx = ctx.clone().with_progress(Arc::new(CancelScf(ctx)));
    let error = extended::run_rohf_with_guess(
        &ctx,
        &mol,
        &basis,
        &sites(&models),
        settings(),
        Convention::Roothaan,
        &c,
    )
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert!(ctx.check_cancelled().is_err());
    assert_eq!(ctx.memory().used(), 0);
}
