//! Original-source spectra and admitted ownership, independent of job metadata.
use qemicore_common::{
    QError,
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::budget::active_subspace::determinants::{
    Sector, Space,
    transformed::factorized::{self as native, Active, Source, retained as bound},
};
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

#[path = "retained_active_bound/oracle.rs"]
mod oracle;
use oracle::{Fixture, ground, tensor, transform};

fn sector() -> Sector {
    Sector { alpha: 2, beta: 1 }
}
fn space() -> Space {
    Space { core: 2, active: 5 }
}
fn correction(e: &bound::Evidence) -> [u64; 2] {
    e.correction_ha().map(f64::to_bits)
}

#[test]
fn common_source_composition_matches_primitives_and_independent_sector_spectra() {
    let f = Fixture::new();
    for sector in [sector(), Sector { alpha: 2, beta: 2 }] {
        for space in [space(), Space { core: 0, active: 7 }] {
            let ctx = Ctx::new();
            let out = bound::project_with(&ctx, f.source(), sector, space, |i| Ok(f.g[i])).unwrap();
            let p = out.operator();
            let trial = oracle::trial(sector, space, 3);
            let a = native::run(&Ctx::new(), f.source(), sector, space, &trial, p).unwrap();
            let r = native::residual::run(&Ctx::new(), &f.g, &f.factors, &f.c).unwrap();
            assert_eq!(out.evidence().active(), &a);
            assert_eq!(out.evidence().source(), &r);
            assert_eq!(
                correction(out.evidence()),
                native::residual::compose_correction(
                    r.operator_norm_upper_ha(),
                    a.minus_ha(),
                    a.plus_ha(),
                )
                .unwrap()
                .map(f64::to_bits)
            );
            let original = ground(
                &transform(&f.h, &f.c),
                &oracle::transform_tensor(&f.g, &f.c),
                sector,
            );
            let active_sector = Sector {
                alpha: sector.alpha - space.core.count_ones() as usize,
                beta: sector.beta - space.core.count_ones() as usize,
            };
            let actual = ground(
                p.one_body,
                &tensor(p.factors, p.one_body.rows()),
                active_sector,
            ) + p.scalar_ha;
            let [minus, plus] = out.evidence().correction_ha();
            // Independent point eigensolver uncertainty, not production enclosure slack.
            assert!(original - actual >= -minus - 1e-10);
            assert!(original - actual <= plus + 1e-10);
            let term = out.evidence().term();
            assert_eq!(
                (term.kind, term.basis),
                (TermKind::ActiveSpace, ConfidenceBasis::Bound)
            );
            assert_eq!(
                [term.minus.to_bits(), term.plus.to_bits()],
                correction(out.evidence())
            );
            assert!(term.source.unwrap().contains("REPLACES both"));
            assert!(ctx.memory().used() > 0);
            drop(out);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn supplied_actual_operator_and_scalar_are_compared_without_refit() {
    let f = Fixture::new();
    let mut p = native::project(&Ctx::new(), f.source(), space()).unwrap();
    p.one_body.set(0, 0, p.one_body.get(0, 0) + 0.125);
    let changed = p.factors[0].get(0, 0) - 0.25;
    p.factors[0].set(0, 0, changed);
    p.factors.pop();
    p.core_energy += 0.5;
    let active = Active {
        one_body: &p.one_body,
        factors: &p.factors,
        scalar_ha: p.core_energy,
    };
    let before = (
        p.one_body.as_slice().to_vec(),
        p.factors[0].as_slice().to_vec(),
        p.core_energy.to_bits(),
    );
    let e = bound::run_with(
        &Ctx::new(),
        f.source(),
        sector(),
        space(),
        &oracle::trial(sector(), space(), 3),
        active,
        |i| Ok(f.g[i]),
    )
    .unwrap();
    assert!(e.active().operator_mismatch_upper_ha() > 0.5);
    assert_eq!((e.source().factors(), e.active().active_factors()), (2, 1));
    assert_eq!(
        e.active().active_scalar_ha().to_bits(),
        p.core_energy.to_bits()
    );
    assert_eq!(
        before,
        (
            p.one_body.as_slice().to_vec(),
            p.factors[0].as_slice().to_vec(),
            p.core_energy.to_bits()
        )
    );
    let source_ground = ground(
        &transform(&f.h, &f.c),
        &oracle::transform_tensor(&f.g, &f.c),
        sector(),
    );
    let actual_ground = ground(
        &p.one_body,
        &tensor(&p.factors, 2),
        Sector { alpha: 1, beta: 0 },
    ) + p.core_energy;
    assert!(source_ground - actual_ground >= -e.correction_ha()[0] - 1e-10);
    assert!(source_ground - actual_ground <= e.correction_ha()[1] + 1e-10);
}

#[test]
fn native_spectral_and_thc_reconstructions_share_original_source_not_rounded_products() {
    use qemicore_resource::{encoding::DoubleFactorized, thc};
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(2, 2, vec![-1., 0.125, 0.125, 0.25]).unwrap();
    let originals = vec![
        Matrix::from_col_major(2, 2, vec![0.75, 0.25, 0.25, -0.125]).unwrap(),
        Matrix::from_col_major(2, 2, vec![0.125, -0.25, -0.25, 0.5]).unwrap(),
    ];
    let g = tensor(&originals, 2);
    let c = Matrix::identity(2);
    let sector = Sector { alpha: 1, beta: 1 };
    let space = Space { core: 0, active: 3 };
    let spectral = DoubleFactorized::from_vectors(&ctx, &originals, 0.2).unwrap();
    let spectral_factors: Vec<_> = (0..spectral.summary().eigenvalues.len())
        .map(|i| spectral.reconstruct_factor(&ctx, i).unwrap())
        .collect();
    let leaves = thc::pair_leaves(&ctx, 2, 1).unwrap();
    let fit = thc::fit_thc(&ctx, &originals, &leaves, thc::Settings::default()).unwrap();
    let thc_factors: Vec<_> = (0..fit.mixing().cols())
        .map(|i| fit.reconstruct_factor(&ctx, i).unwrap())
        .collect();
    let expected = ground(&h, &g, sector);
    for factors in [&spectral_factors, &thc_factors] {
        let source = Source {
            one_body: &h,
            factors,
            coefficients: &c,
        };
        let out = bound::project_with(&ctx, source, sector, space, |i| Ok(g[i])).unwrap();
        assert!(out.evidence().source().operator_norm_upper_ha() > 0.);
        let p = out.operator();
        let actual = ground(p.one_body, &tensor(p.factors, 2), sector) + p.scalar_ha;
        let [minus, plus] = out.evidence().correction_ha();
        assert!(expected - actual >= -minus - 1e-10 && expected - actual <= plus + 1e-10);
        assert_eq!(p.factors.len(), factors.len());
    }
}

#[test]
fn every_original_quartet_is_visited_once_and_provider_errors_are_preserved() {
    let f = Fixture::new();
    let ctx = Ctx::new();
    let mut seen = vec![0; f.g.len()];
    let out = bound::project_with(&ctx, f.source(), sector(), space(), |i| {
        seen[i] += 1;
        Ok(f.g[i])
    })
    .unwrap();
    assert!(seen.iter().all(|&n| n == 1));
    drop(out);
    let err = bound::project_with(&ctx, f.source(), sector(), space(), |i| {
        if i == 80 {
            Err(QError::Internal {
                location: "original-provider".into(),
                message: "deliberate".into(),
            })
        } else {
            Ok(f.g[i])
        }
    })
    .unwrap_err();
    assert!(err.to_string().contains("original-provider"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_and_maximum_dimensions_ranks_and_subnormal_residuals_remain_explicit() {
    for (a, n, rank) in [(1, 0, 0), (32, 8, 0), (1, 1, 1024)] {
        let h = Matrix::square(a);
        let c = Matrix::zeros(a, n);
        let f = vec![Matrix::square(a); rank];
        let source = Source {
            one_body: &h,
            factors: &f,
            coefficients: &c,
        };
        let sector = Sector { alpha: 0, beta: 0 };
        let space = Space {
            core: 0,
            active: (1 << n) - 1,
        };
        let ctx = Ctx::new().with_memory_limit(
            bound::construction_workspace_bytes(a, n, rank, sector, space).unwrap(),
        );
        let mut seen = 0;
        let out = bound::project_with(&ctx, source, sector, space, |_| {
            seen += 1;
            Ok(1.)
        })
        .unwrap();
        assert_eq!(seen, a.pow(4));
        assert_eq!(correction(out.evidence()), [0_f64.to_bits(); 2]);
        assert!(out.evidence().source().maximum_residual_upper_ha() >= 1.);
        drop(out);
        assert_eq!(ctx.memory().used(), 0);
    }
    let h = Matrix::square(1);
    let c = Matrix::identity(1);
    let source = Source {
        one_body: &h,
        factors: &[],
        coefficients: &c,
    };
    let out = bound::project_with(
        &Ctx::new(),
        source,
        Sector { alpha: 1, beta: 1 },
        Space { core: 0, active: 1 },
        |_| Ok(f64::from_bits(1)),
    )
    .unwrap();
    assert!(out.evidence().correction_ha()[0] >= 2. * f64::from_bits(1));
}

#[test]
fn malformed_actual_sources_and_zero_weight_directions_refuse_without_partial_output() {
    let mut f = Fixture::new();
    f.c = Matrix::zeros(3, 3);
    let ctx = Ctx::new();
    let mut bad = f.g.clone();
    bad[1] = bad[1].next_up();
    assert!(bound::project_with(&ctx, f.source(), sector(), space(), |i| Ok(bad[i])).is_err());
    bad = f.g.clone();
    bad[80] = f64::NAN;
    assert!(bound::project_with(&ctx, f.source(), sector(), space(), |i| Ok(bad[i])).is_err());
    let p = native::project(&ctx, f.source(), space()).unwrap();
    let wrong = Active {
        one_body: &p.one_body,
        factors: &p.factors,
        scalar_ha: f64::INFINITY,
    };
    assert!(
        bound::run_with(
            &ctx,
            f.source(),
            sector(),
            space(),
            &oracle::trial(sector(), space(), 3),
            wrong,
            |_| panic!("invalid actual operator reached source")
        )
        .is_err()
    );
    let changed = f.factors[0].get(0, 1).next_up();
    f.factors[0].set(0, 1, changed);
    assert!(
        bound::project_with(&ctx, f.source(), sector(), space(), |_| panic!(
            "asymmetric input"
        ))
        .is_err()
    );
    for (a, n, r) in [(0, 0, 0), (33, 1, 0), (9, 9, 0), (1, 2, 0), (1, 1, 1025)] {
        assert!(
            bound::construction_workspace_bytes(
                a,
                n,
                r,
                Sector { alpha: 0, beta: 0 },
                Space { core: 0, active: 0 }
            )
            .is_err()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_occupied_admission_hold_output_until_owner_drop() {
    let f = Fixture::new();
    let quote =
        bound::construction_workspace_bytes(3, 3, f.factors.len(), sector(), space()).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        bound::project_with(&short, f.source(), sector(), space(), |_| panic!(
            "unadmitted callback"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        bound::project_with(&ctx, f.source(), sector(), space(), |_| panic!(
            "occupied callback"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(occupied);
    let out = bound::project_with(&ctx, f.source(), sector(), space(), |i| Ok(f.g[i])).unwrap();
    let retained = ctx.memory().used();
    assert!(retained > 0 && retained < quote);
    assert_eq!(
        bound::project_with(&ctx, f.source(), sector(), space(), |_| panic!(
            "live owner callback"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let p = out.operator();
    let bytes =
        bound::workspace_bytes(3, 3, f.factors.len(), p.factors.len(), sector(), space()).unwrap();
    let comparison = Ctx::new().with_memory_limit(bytes);
    let comparison_short = Ctx::new().with_memory_limit(bytes - 1);
    let trial = oracle::trial(sector(), space(), 3);
    assert_eq!(
        bound::run_with(
            &comparison_short,
            f.source(),
            sector(),
            space(),
            &trial,
            p,
            |_| panic!("unadmitted comparison provider")
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(
        bound::run_with(&comparison, f.source(), sector(), space(), &trial, p, |i| {
            Ok(f.g[i])
        })
        .unwrap(),
        *out.evidence()
    );
    assert_eq!(comparison.memory().used(), 0);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonfinite_endpoint_and_composition_overflow_never_publish_evidence() {
    let ctx = Ctx::new();
    let h = Matrix::square(1);
    let c = Matrix::identity(1);
    let source = Source {
        one_body: &h,
        factors: &[],
        coefficients: &c,
    };
    let sector = Sector { alpha: 0, beta: 0 };
    let space = Space { core: 0, active: 1 };
    // Each independent bound is finite, but their required outward sum is not.
    let actual = Active {
        one_body: &h,
        factors: &[],
        scalar_ha: 1.4e308,
    };
    let active = native::run(&ctx, source, sector, space, &[1.], actual).unwrap();
    let residual = native::residual::run(&ctx, &[3.0e307], &[], &c).unwrap();
    assert!(active.minus_ha().is_finite() && residual.operator_norm_upper_ha().is_finite());
    assert!(bound::run_with(&ctx, source, sector, space, &[1.], actual, |_| Ok(3.0e307)).is_err());
    let huge = vec![Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap()];
    let bad = Source {
        factors: &huge,
        ..source
    };
    assert!(
        bound::project_with(&ctx, bad, sector, space, |_| panic!(
            "overflowed construction"
        ))
        .is_err()
    );
    assert!(bound::project_with(&ctx, source, sector, space, |_| Ok(f64::MAX)).is_err());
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
fn cancellation_at_construction_comparison_source_and_publication_releases_every_owner() {
    let f = Fixture::new();
    for stage in [
        "retained_bound_construct",
        "factor_bound_project",
        "factor_bound_project_publish",
        "retained_bound_validate",
        "factor_bound_publish",
        "retained_bound_source",
        "factor_residual_validate",
        "factor_residual_weights",
        "factor_residual_quartets",
        "factor_residual_publish",
        "retained_bound_compose",
        "retained_bound_publish",
        "retained_bound_construct_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::project_with(&live, f.source(), sector(), space(), |i| Ok(f.g[i]))
                .unwrap_err()
                .code(),
            "CANCELLED",
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn complete_owned_operator_and_evidence_are_identical_across_workers() {
    let f = Fixture::new();
    let compute = || {
        let out = bound::project_with(&Ctx::new(), f.source(), sector(), space(), |i| Ok(f.g[i]))
            .unwrap();
        let p = out.operator();
        (
            *out.evidence(),
            p.one_body
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            p.factors
                .iter()
                .flat_map(|v| v.as_slice().iter().map(|v| v.to_bits()))
                .collect::<Vec<_>>(),
            p.scalar_ha.to_bits(),
        )
    };
    let expected = compute();
    for n in [1, 2, 8] {
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..n).map(|_| scope.spawn(compute)).collect();
            for worker in workers {
                assert_eq!(worker.join().unwrap(), expected);
            }
        });
    }
}
