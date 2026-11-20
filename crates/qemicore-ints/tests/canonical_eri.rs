//! Exact dense scatter equivalence, including repeated angular-momentum shells.
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::{
    QError,
    ctx::{Ctx, Progress, ProgressSink},
};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, Screening,
    backend::native::mcmurchie_davidson::canonical_eri as source,
};
use qemicore_mol::Point;
use std::sync::Arc;

fn custom(pure: bool) -> BasisSet {
    let mut shells = Vec::new();
    for (i, l) in [0, 1, 1, 2].into_iter().enumerate() {
        let mut shell = Shell::new(
            l,
            vec![0.7, 1.2],
            &[0.6, 0.3],
            Point::bohr(i as f64 * 0.2, 0.13, -0.1),
            0,
        )
        .unwrap();
        shell.pure = pure;
        shells.push(shell);
    }
    BasisSet {
        shells,
        name: "canonical-source-test".into(),
    }
}
fn verify(basis: &BasisSet, threshold: f64) -> Vec<u64> {
    let ctx = Ctx::new();
    let screening = Screening { threshold };
    let dense = MdEngine
        .eri_dense(&ctx, basis, screening, Derivative::Value)
        .unwrap();
    let bytes = source::workspace_bytes(&ctx, basis).unwrap();
    let admitted = Ctx::new().with_memory_limit(bytes);
    let result = source::run(&admitted, basis, screening, |stream| {
        assert_eq!(stream.ao_functions(), basis.n_functions());
        let mut bits = vec![0; dense.len()];
        for index in (0..dense.len()).rev() {
            bits[index] = stream.get(index)?.to_bits();
            assert_eq!(
                bits[index],
                dense[index].to_bits(),
                "{index}, threshold={threshold}"
            );
        }
        for index in (0..dense.len()).step_by(13) {
            assert_eq!(stream.get(index)?.to_bits(), dense[index].to_bits());
        }
        assert!(stream.get(dense.len()).is_err());
        Ok(bits)
    })
    .unwrap();
    assert_eq!(admitted.memory().used(), 0);
    result
}
#[test]
fn molecular_sources_match_dense_for_all_screening_regimes() {
    for geometry in [
        "H 0 0 0\nH 0 0 0.74",
        "Li 0 0 0\nH 0 0 1.6",
        "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587",
    ] {
        let mol = qemicore_mol::io::xyz::parse(geometry, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for threshold in [0., 1e-12, 0.1, 1e100] {
            verify(&basis, threshold);
        }
    }
}
#[test]
fn repeated_cartesian_and_pure_spd_shells_reproduce_the_last_dense_writer() {
    for pure in [false, true] {
        let basis = custom(pure);
        for threshold in [0., 0.1, 1e100] {
            verify(&basis, threshold);
        }
    }
}
#[test]
fn exact_short_and_occupied_provider_lifetime_admission() {
    let basis = custom(true);
    let bytes = source::workspace_bytes(&Ctx::new(), &basis).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    source::run(&ctx, &basis, Screening::default(), |stream| {
        assert_eq!(ctx.memory().used(), bytes);
        assert!(stream.get(0)?.is_finite());
        Ok(())
    })
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        source::run::<()>(&short, &basis, Screening::default(), |_| panic!(
            "unadmitted callback"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        source::run(&ctx, &basis, Screening::default(), |_| Ok(()))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    assert_eq!(ctx.memory().used(), 0);
}
#[test]
fn malformed_inputs_and_original_consumer_failures_are_not_hidden() {
    let ctx = Ctx::new();
    let basis = custom(false);
    for threshold in [-1., f64::NAN, f64::INFINITY] {
        assert!(source::run(&ctx, &basis, Screening { threshold }, |_| Ok(())).is_err());
    }
    let mut invalid = basis.clone();
    invalid.shells[0].exponents[0] = 0.;
    assert!(source::workspace_bytes(&ctx, &invalid).is_err());
    let invalid = BasisSet {
        shells: vec![basis.shells[0].clone(); 33],
        name: "too-large".into(),
    };
    assert!(source::workspace_bytes(&ctx, &invalid).is_err());
    let error = source::run(&ctx, &basis, Screening::default(), |_| {
        Err::<(), _>(QError::Internal {
            location: "source-consumer".into(),
            message: "original consumer error".into(),
        })
    })
    .unwrap_err();
    assert!(error.to_string().contains("original consumer error"));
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
fn each_live_source_stage_cancels_and_releases_its_owner() {
    let basis = custom(true);
    for stage in [
        "ao_eri_source_bounds",
        "ao_eri_source_quartet",
        "ao_eri_source_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            source::run(&live, &basis, Screening::default(), |stream| stream.get(0))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
#[test]
fn concurrent_sources_preserve_every_value_bit() {
    let basis = custom(true);
    let expected = verify(&basis, 1e-12);
    for count in [1, 2, 8] {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..count)
                .map(|_| scope.spawn(|| verify(&basis, 1e-12)))
                .collect();
            for job in jobs {
                assert_eq!(job.join().unwrap(), expected);
            }
        });
    }
}
