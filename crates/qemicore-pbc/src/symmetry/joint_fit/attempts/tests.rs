use super::super::{attempt, attempt_observed};
use super::*;
use crate::{Lattice, Site, symmetry::Operation};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const INVERSION: [[[i32; 3]; 3]; 2] = [ID, [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]];
const LIMITS: Limits = Limits {
    iterations: 2000,
    products: 1_000_000,
};

fn settings() -> Settings {
    Settings {
        max_principal_strain: 0.01,
        max_site_displacement: Length::bohr(0.012),
        validation_tolerance: Length::bohr(1e-9),
    }
}
fn crystal(rows: [[f64; 3]; 3], positions: Vec<[f64; 3]>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        positions
            .into_iter()
            .map(|fractional| Site { z: 1, fractional })
            .collect(),
    )
    .unwrap()
}
fn identity(n: usize) -> (Crystal, Vec<SiteImage>, Settings) {
    (
        crystal(
            [[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]],
            vec![[0.25, 0.125, 0.375]; n],
        ),
        (0..n)
            .map(|target| SiteImage {
                target,
                shift: [0; 3],
            })
            .collect(),
        Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
            ..settings()
        },
    )
}
fn inversion(repeats: usize) -> (Crystal, Vec<SiteImage>) {
    let motif = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    let n = 6 * repeats;
    let sites = (0..n)
        .map(|i| {
            let j = i % 6;
            let mut p = motif[j];
            p[0] += if j < 4 { 0.01 } else { -0.01 };
            p
        })
        .collect();
    let maps = (0..2)
        .flat_map(|g| {
            (0..n).map(move |i| SiteImage {
                target: if g == 0 { i } else { i ^ 1 },
                shift: [0; 3],
            })
        })
        .collect();
    (
        crystal([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites),
        maps,
    )
}
fn snapshot(f: &Fitted<'_>) -> String {
    let d = f.diagnostics();
    format!(
        "{:?}",
        (
            f.crystal()
                .lattice()
                .vectors_bohr()
                .map(|r| r.map(f64::to_bits)),
            f.crystal()
                .sites()
                .iter()
                .map(|s| (s.z, s.fractional.map(f64::to_bits)))
                .collect::<Vec<_>>(),
            f.translations()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>(),
            f.fractional_corrections()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>(),
            f.additional_corrections()
                .iter()
                .map(|r| r.map(f64::to_bits))
                .collect::<Vec<_>>(),
            f.origin().map(f64::to_bits),
            (
                d.iterations,
                d.products,
                d.principal_strain.to_bits(),
                d.max_site_displacement.as_bohr().to_bits(),
                d.site_residual.as_bohr().to_bits(),
                d.product_residual.as_bohr().to_bits()
            ),
        )
    )
}
fn outcome_snapshot(a: &Attempt<'_>) -> String {
    match a {
        Attempt::Fitted(f) => snapshot(f),
        Attempt::Unresolved(e) => format!("{e:?}"),
    }
}

#[test]
fn accepted_empty_and_additional_observation_attempts_match_legacy_bits() {
    let (source, maps, zero) = identity(1);
    let ctx = Ctx::new();
    let hash = source.content_hash(&ctx).unwrap();
    let legacy = super::super::run(&ctx, &source, &[ID], &maps, zero, LIMITS).unwrap();
    let direct = attempt(&ctx, &source, &[ID], &maps, zero, LIMITS).unwrap();
    let empty = attempt_observed(&ctx, &source, &[ID], &maps, &[], zero, LIMITS).unwrap();
    assert_eq!(outcome_snapshot(&direct), snapshot(&legacy));
    assert_eq!(outcome_snapshot(&empty), snapshot(&legacy));
    let observed = [Observation {
        site: 0,
        fractional: [0.375, 0.125, 0.375],
    }];
    let s = Settings {
        max_site_displacement: Length::bohr(0.25),
        ..zero
    };
    let legacy =
        super::super::run_observed(&ctx, &source, &[ID], &maps, &observed, s, LIMITS).unwrap();
    let current = attempt_observed(&ctx, &source, &[ID], &maps, &observed, s, LIMITS).unwrap();
    assert_eq!(outcome_snapshot(&current), snapshot(&legacy));
    let Attempt::Fitted(f) = current else {
        panic!("witness required")
    };
    assert_eq!(f.additional_corrections().len(), 1);
    assert_eq!(source.content_hash(&ctx).unwrap(), hash);
}

#[test]
fn one_iteration_is_typed_unresolved_with_actual_counts_not_infeasible() {
    let (source, maps) = inversion(1);
    let ctx = Ctx::new();
    let short = Limits {
        iterations: 1,
        ..LIMITS
    };
    let Attempt::Unresolved(exhausted) =
        attempt(&ctx, &source, &INVERSION, &maps, settings(), short).unwrap()
    else {
        panic!("one candidate must remain unresolved")
    };
    assert_eq!(
        exhausted,
        IterationExhaustion {
            iterations: 1,
            products: 52
        }
    );
    let legacy =
        super::super::run(&ctx, &source, &INVERSION, &maps, settings(), short).unwrap_err();
    assert_eq!(legacy.code(), "UNSUPPORTED");
    assert_eq!(legacy.to_string(), legacy_error(exhausted).to_string());
    assert!(
        legacy.to_string().contains(
            "iteration ceiling reached without a validated witness; feasibility unresolved"
        )
    );
    let QError::Unsupported { what, hint } = legacy else {
        panic!("legacy exhaustion category changed")
    };
    assert_eq!(
        what,
        "symmetry.joint_fit: iteration ceiling reached without a validated witness; feasibility unresolved"
    );
    assert_eq!(
        hint.as_deref(),
        Some(
            "inspect conditioning, supplied action and explicit limits; refusal is not proof of infeasibility"
        )
    );
    let adequate = attempt(&ctx, &source, &INVERSION, &maps, settings(), LIMITS).unwrap();
    let Attempt::Fitted(f) = adequate else {
        panic!("adequate iterations must find the known witness")
    };
    assert!(f.diagnostics().iterations > 1);
    assert!(f.diagnostics().max_site_displacement.as_bohr() <= 0.012);
    let legacy = super::super::run(&ctx, &source, &INVERSION, &maps, settings(), LIMITS).unwrap();
    assert_eq!(snapshot(&f), snapshot(&legacy));
}

#[test]
fn invalid_input_product_and_observation_failures_remain_outer_errors() {
    let (source, maps, zero) = identity(1);
    let ctx = Ctx::new();
    for result in [
        attempt(
            &ctx,
            &source,
            &[ID],
            &maps,
            Settings {
                validation_tolerance: Length::bohr(0.),
                ..zero
            },
            LIMITS,
        ),
        attempt(
            &ctx,
            &source,
            &[ID],
            &maps,
            zero,
            Limits {
                iterations: 0,
                ..LIMITS
            },
        ),
        attempt(
            &ctx,
            &source,
            &[ID],
            &maps,
            zero,
            Limits {
                products: 2,
                ..LIMITS
            },
        ),
        attempt(&ctx, &source, &[], &maps, zero, LIMITS),
        attempt_observed(
            &ctx,
            &source,
            &[ID],
            &maps,
            &[Observation {
                site: 1,
                fractional: [0.; 3],
            }],
            zero,
            LIMITS,
        ),
        attempt_observed(
            &ctx,
            &source,
            &[ID],
            &maps,
            &[Observation {
                site: 0,
                fractional: [f64::NAN; 3],
            }],
            zero,
            LIMITS,
        ),
    ] {
        assert!(result.is_err());
    }
    let (source, maps) = inversion(1);
    let noninvariant = [Observation {
        site: 0,
        fractional: source.sites()[0].fractional,
    }];
    let error = attempt_observed(
        &ctx,
        &source,
        &INVERSION,
        &maps,
        &noninvariant,
        settings(),
        LIMITS,
    )
    .unwrap_err();
    assert!(error.to_string().contains("not invariant"));
    let (source, maps, zero) = identity(2);
    let duplicate = [maps[0], maps[1], maps[1], maps[0]];
    let error = attempt(&ctx, &source, &[ID; 2], &duplicate, zero, LIMITS).unwrap_err();
    assert!(error.to_string().contains("identical affine operations"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exhausted_attempt_has_exact_peak_admission_and_releases_every_reservation() {
    let (source, maps) = inversion(128);
    let n = source.sites().len();
    let bytes = 2048 * u64::try_from(n + 2 + 1).unwrap() + 4096;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let short = Limits {
        iterations: 1,
        ..LIMITS
    };
    let Attempt::Unresolved(e) =
        attempt(&ctx, &source, &INVERSION, &maps, settings(), short).unwrap()
    else {
        panic!("iteration limit")
    };
    assert_eq!(e.iterations, 1);
    assert_eq!(e.products, 4 * (2 * u64::try_from(n).unwrap() + 1));
    assert_eq!(ctx.memory().used(), 0);
    let one_short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        attempt(&one_short, &source, &INVERSION, &maps, settings(), short)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(one_short.memory().used(), 0);
}

#[test]
fn accepted_box_keeps_only_the_existing_retained_admission() {
    assert!(std::mem::size_of::<Fitted<'_>>() <= 4096);
    let (source, maps, zero) = identity(8192);
    let bytes = 128 * (8192 + 1 + 1) + 4096;
    let legacy_ctx = Ctx::new();
    let legacy = super::super::run(&legacy_ctx, &source, &[ID], &maps, zero, LIMITS).unwrap();
    assert_eq!(legacy_ctx.memory().used(), bytes);
    let ctx = Ctx::new();
    let current = attempt(&ctx, &source, &[ID], &maps, zero, LIMITS).unwrap();
    assert!(matches!(current, Attempt::Fitted(_)));
    assert_eq!(ctx.memory().used(), bytes);
    drop(current);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(legacy_ctx.memory().used(), bytes);
    drop(legacy);
    assert_eq!(legacy_ctx.memory().used(), 0);
}

#[derive(Clone, Copy)]
enum CancelAt {
    Entry,
    Iteration,
    Completion,
}
struct Cancel {
    ctx: Ctx,
    at: CancelAt,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        let iteration = matches!(self.at, CancelAt::Iteration)
            && p.stage.ends_with("symmetry/joint_fit")
            && p.iteration == Some(1)
            && p.fraction.is_none();
        let complete = matches!(self.at, CancelAt::Completion)
            && p.stage.ends_with("symmetry/joint_fit/attempt")
            && p.fraction == Some(1.);
        if iteration || complete {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_iteration_and_both_completion_outcomes_honor_cancellation() {
    let (source, maps) = inversion(128);
    let short = Limits {
        iterations: 1,
        ..LIMITS
    };
    for at in [CancelAt::Entry, CancelAt::Iteration, CancelAt::Completion] {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            at,
        }));
        if matches!(at, CancelAt::Entry) {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            attempt(&running, &source, &INVERSION, &maps, settings(), short)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let (source, maps, zero) = identity(8192);
    let ctx = Ctx::new();
    let running = ctx.clone().with_progress(Arc::new(Cancel {
        ctx: ctx.clone(),
        at: CancelAt::Completion,
    }));
    assert_eq!(
        attempt(&running, &source, &[ID], &maps, zero, LIMITS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn accepted_and_unresolved_attempts_keep_all_bits_across_threads() {
    let (source, maps) = inversion(1);
    let mut reference = None;
    for threads in [1, 2, 8] {
        let current = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                [
                    Limits {
                        iterations: 1,
                        ..LIMITS
                    },
                    LIMITS,
                ]
                .map(|limits| {
                    outcome_snapshot(
                        &attempt(&ctx, &source, &INVERSION, &maps, settings(), limits).unwrap(),
                    )
                })
            });
        if let Some(expected) = &reference {
            assert_eq!(expected, &current);
        } else {
            reference = Some(current);
        }
    }
}
