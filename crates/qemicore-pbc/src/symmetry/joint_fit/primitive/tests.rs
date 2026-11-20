mod attempts;

use super::*;
use crate::{
    Lattice, Site,
    symmetry::{Operation, translation_frame},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const LIMITS: Limits = Limits {
    iterations: 2000,
    products: 1_000_000,
};

fn settings() -> Settings {
    Settings {
        max_principal_strain: 0.25,
        max_site_displacement: Length::bohr(1. / 16.),
        validation_tolerance: Length::bohr(1e-9),
    }
}

fn crystal(rows: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn identities(n: usize) -> Vec<SiteImage> {
    (0..n)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect()
}

fn doubled(shear: i32, hand: i32, copies: usize) -> (Crystal, Vec<SiteImage>) {
    let rows = [
        [6. * f64::from(hand), 4. * f64::from(shear), 0.],
        [0., 4., 0.],
        [0., 0., 5.],
    ];
    let mut sites = Vec::new();
    let mut maps = Vec::new();
    for c in 0..copies {
        for i in 0..2 {
            let x = if i == 0 { 1. / 128. } else { 0.5 - 1. / 128. };
            sites.push(Site {
                z: if c == 0 { 1 } else { 8 },
                fractional: [
                    f64::from(hand) * x,
                    -f64::from(hand * shear) * x,
                    c as f64 / 4.,
                ],
            });
        }
    }
    for g in 0..2 {
        for c in 0..copies {
            for i in 0..2 {
                let translated = i + g;
                let carry = i32::try_from(translated / 2).unwrap();
                maps.push(SiteImage {
                    target: 2 * c + translated % 2,
                    shift: [hand * carry, -hand * shear * carry, 0],
                });
            }
        }
    }
    (crystal(rows, sites), maps)
}

#[test]
fn identity_frame_retains_source_identity_with_zero_bounds() {
    let source = crystal(
        [[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]],
        vec![Site {
            z: 1,
            fractional: [0.25, 0.125, 0.375],
        }],
    );
    let ctx = Ctx::new();
    let maps = identities(1);
    let frame = translation_frame::run(&ctx, &source, &[ID], &maps, 3).unwrap();
    let hash = source.content_hash(&ctx).unwrap();
    let out = run(
        &ctx,
        &source,
        &frame,
        &[ID],
        &maps,
        Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
            ..settings()
        },
        LIMITS,
    )
    .unwrap();
    assert_eq!(out.source_hash(), hash);
    assert_eq!(out.source_crystal().content_hash(&ctx).unwrap(), hash);
    assert_eq!(source.content_hash(&ctx).unwrap(), hash);
    assert_eq!(out.fractional_corrections(), &[[0.; 3]]);
    assert_eq!(
        out.diagnostics().max_site_displacement.as_bohr().to_bits(),
        0_f64.to_bits()
    );
    assert_eq!(out.multiplicity(), 1);
}

#[test]
fn all_source_observations_survive_species_shears_and_handedness() {
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            let (source, maps) = doubled(shear, hand, 2);
            let ctx = Ctx::new();
            let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 36).unwrap();
            let hash = source.content_hash(&ctx).unwrap();
            let out = run(
                &ctx,
                &source,
                &frame,
                &[ID],
                &identities(2),
                settings(),
                LIMITS,
            )
            .unwrap();
            assert_eq!(out.source_hash(), hash);
            assert_eq!(source.content_hash(&ctx).unwrap(), hash);
            assert_eq!(out.mapping(), &[0, 0, 1, 1]);
            assert_eq!(out.representatives(), &[0, 2]);
            assert_eq!(out.primitive().additional_corrections().len(), 2);
            assert_eq!(out.source_crystal().lattice().is_right_handed(), hand > 0);
            let mut maximum = 0_f64;
            for (i, (old, fitted)) in source
                .sites()
                .iter()
                .zip(out.source_crystal().sites())
                .enumerate()
            {
                assert_eq!(old.z, fitted.z);
                let correction = std::array::from_fn(|a| fitted.fractional[a] - old.fractional[a]);
                assert_eq!(
                    out.fractional_corrections()[i].map(f64::to_bits),
                    correction.map(f64::to_bits)
                );
                let p = out
                    .source_crystal()
                    .lattice()
                    .cartesian(correction)
                    .unwrap();
                assert!(p.x.hypot(p.y).hypot(p.z) <= settings().max_site_displacement.as_bohr());
                maximum = maximum.max(p.x.hypot(p.y).hypot(p.z));
                let primitive = out.primitive().crystal();
                let site = primitive.sites()[out.mapping()[i]].fractional;
                let point = primitive
                    .lattice()
                    .cartesian(std::array::from_fn(|a| {
                        site[a] + out.primitive_images()[i][a] as f64
                    }))
                    .unwrap();
                let actual = out
                    .source_crystal()
                    .lattice()
                    .cartesian(fitted.fractional)
                    .unwrap();
                assert!(
                    (actual.x - point.x)
                        .hypot(actual.y - point.y)
                        .hypot(actual.z - point.z)
                        <= settings().validation_tolerance.as_bohr()
                );
            }
            assert_eq!(
                maximum.to_bits(),
                out.diagnostics().max_site_displacement.as_bohr().to_bits()
            );
            assert_analytic_midpoint_transport(&ctx, &source, &frame, shear, hand);
        }
    }
}

fn assert_analytic_midpoint_transport(
    ctx: &Ctx,
    source: &Crystal,
    frame: &Frame<'_>,
    shear: i32,
    hand: i32,
) {
    // The solver returns its first feasible witness, not a midpoint/nearest fit.
    // Pin the exact midpoint transport separately using this family's analytic
    // row-Hermite basis: H_xy = [[1, shear mod 2], [0, 2]].
    let parity = shear.rem_euclid(2);
    let primitive = crystal(
        [
            [3. * f64::from(hand), 2. * f64::from(shear + parity), 0.],
            [0., 4., 0.],
            [0., 0., 5.],
        ],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 8,
                fractional: [0., 0., 0.25],
            },
        ],
    );
    let prepared = transport::prepare(ctx, source, frame).unwrap();
    let out = witness::check(
        ctx,
        source,
        frame,
        &prepared.numbers,
        &primitive,
        settings(),
    )
    .unwrap();
    for (actual, expected) in out
        .crystal
        .lattice()
        .vectors_bohr()
        .into_iter()
        .flatten()
        .zip(source.lattice().vectors_bohr().into_iter().flatten())
    {
        assert!((actual - expected).abs() < 2e-11);
    }
    for (i, (old, fitted)) in source.sites().iter().zip(out.crystal.sites()).enumerate() {
        let correction = std::array::from_fn(|a| fitted.fractional[a] - old.fractional[a]);
        assert_eq!(
            out.corrections[i].map(f64::to_bits),
            correction.map(f64::to_bits)
        );
        let p = out.crystal.lattice().cartesian(correction).unwrap();
        assert!(
            (p.x.abs() - 3. / 64.).abs() < 2e-11,
            "shear={shear} hand={hand} site={i} movement={p:?}"
        );
        assert!(
            p.y.abs() < 2e-11 && p.z.abs() < 2e-11,
            "shear={shear} hand={hand} site={i} movement={p:?}"
        );
    }
}

#[test]
fn primitive_quarter_turn_need_not_be_an_integer_supercell_rotation() {
    let (source, maps) = doubled(0, 1, 1);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let rotations = [
        ID,
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ];
    let out = run(
        &ctx,
        &source,
        &frame,
        &rotations,
        &[SiteImage {
            target: 0,
            shift: [0; 3],
        }; 4],
        settings(),
        LIMITS,
    )
    .unwrap();
    let primitive = out.primitive().crystal().lattice().vectors_bohr();
    assert!((primitive[0][0] - primitive[1][1]).abs() < 2e-11);
    let fitted = out.source_crystal().lattice().vectors_bohr();
    assert!((fitted[0][0] - 2. * primitive[0][0]).abs() < 2e-11);
    assert!((fitted[1][1] - primitive[1][1]).abs() < 2e-11);
    // A^-1 R A has the exact nonintegral entry -1/2 in this supercell.
    assert_eq!(
        frame.coordinate_transform(),
        [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    );
    assert!(out.diagnostics().principal_strain <= settings().max_principal_strain);
    assert!(out.diagnostics().max_site_displacement.as_bohr() <= 1. / 16.);
}

#[test]
fn independent_composition_rejects_representative_only_and_source_strain_violations() {
    let (source, maps) = doubled(0, 1, 1);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let prepared = transport::prepare(&ctx, &source, &frame).unwrap();
    let candidate = |x, y| {
        crystal(
            [[3., 0., 0.], [0., y, 0.], [0., 0., 5.]],
            vec![Site {
                z: 1,
                fractional: [x, 0., 0.],
            }],
        )
    };
    let bounds = Settings {
        max_site_displacement: Length::bohr(3. / 64.),
        ..settings()
    };
    let accepted = witness::check(
        &ctx,
        &source,
        &frame,
        &prepared.numbers,
        &candidate(0., 3.),
        bounds,
    )
    .unwrap();
    assert_eq!(
        accepted
            .diagnostics
            .max_site_displacement
            .as_bohr()
            .to_bits(),
        (3_f64 / 64.).to_bits()
    );
    assert_eq!(
        accepted.diagnostics.principal_strain.to_bits(),
        0.25_f64.to_bits()
    );
    // Keeping the first observation fixes it but moves the second by 6/64.
    let wrong = witness::check(
        &ctx,
        &source,
        &frame,
        &prepared.numbers,
        &candidate(1. / 64., 3.),
        bounds,
    );
    assert!(
        wrong
            .err()
            .unwrap()
            .to_string()
            .contains("displacement exceeds bound")
    );
    let strained = witness::check(
        &ctx,
        &source,
        &frame,
        &prepared.numbers,
        &candidate(0., 2.9),
        bounds,
    );
    assert!(
        strained
            .err()
            .unwrap()
            .to_string()
            .contains("strain exceeds bound")
    );
}

#[test]
fn original_source_gauges_order_and_threads_are_retained() {
    let (original, old_maps) = doubled(0, 1, 2);
    let order = [3, 0, 2, 1];
    let gauge = |i: usize| {
        let i = i32::try_from(i).unwrap();
        [i - 1, 2 - 2 * i, 0]
    };
    let sites = order
        .iter()
        .map(|&i| Site {
            z: original.sites()[i].z,
            fractional: std::array::from_fn(|a| {
                original.sites()[i].fractional[a] + f64::from(gauge(i)[a])
            }),
        })
        .collect();
    let source = crystal(original.lattice().vectors_bohr(), sites);
    let mut maps = Vec::new();
    for block in old_maps.chunks(4) {
        for &i in &order {
            let old = block[i];
            maps.push(SiteImage {
                target: order.iter().position(|&j| j == old.target).unwrap(),
                shift: std::array::from_fn(|a| old.shift[a] + gauge(i)[a] - gauge(old.target)[a]),
            });
        }
    }
    let mut reference = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 36).unwrap();
                let out = run(
                    &ctx,
                    &source,
                    &frame,
                    &[ID],
                    &identities(2),
                    settings(),
                    LIMITS,
                )
                .unwrap();
                assert_eq!(out.mapping(), &[0, 1, 0, 1]);
                assert_eq!(out.representatives(), &[0, 1]);
                let Attempt::Fitted(typed) = attempt(
                    &ctx,
                    &source,
                    &frame,
                    &[ID],
                    &identities(2),
                    settings(),
                    LIMITS,
                )
                .unwrap() else {
                    panic!("expected source witness")
                };
                assert_eq!(
                    attempts::snapshot(&ctx, &typed),
                    attempts::snapshot(&ctx, &out)
                );
                (
                    out.source_crystal().content_hash(&ctx).unwrap(),
                    out.primitive().crystal().content_hash(&ctx).unwrap(),
                    out.diagnostics(),
                    out.fractional_corrections().to_vec(),
                )
            });
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else {
            reference = Some(actual);
        }
    }
}

#[test]
fn incompatible_sources_conversions_and_exact_product_ceiling_are_refused() {
    let (source, maps) = doubled(0, 1, 1);
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 2], &maps, 20).unwrap();
    let reduced_maps = identities(1);
    assert!(
        run(
            &ctx,
            &source,
            &frame,
            &[ID],
            &reduced_maps,
            settings(),
            Limits {
                products: 3,
                ..LIMITS
            }
        )
        .is_ok()
    );
    assert!(
        run(
            &ctx,
            &source,
            &frame,
            &[ID],
            &reduced_maps,
            settings(),
            Limits {
                products: 2,
                ..LIMITS
            }
        )
        .is_err()
    );
    let mut sites = source.sites().to_vec();
    sites[1].z = 8;
    let wrong_species = crystal(source.lattice().vectors_bohr(), sites);
    assert!(
        run(
            &ctx,
            &wrong_species,
            &frame,
            &[ID],
            &reduced_maps,
            settings(),
            LIMITS
        )
        .is_err()
    );
    let wrong_size = crystal(source.lattice().vectors_bohr(), vec![source.sites()[0]]);
    assert!(
        run(
            &ctx,
            &wrong_size,
            &frame,
            &[ID],
            &reduced_maps,
            settings(),
            LIMITS
        )
        .is_err()
    );
    assert!(transport::exact(i64::MAX).is_err());
    assert!(transport::exact((1_i64 << 53) + 1).is_err());
    assert!(transport::exact(-((1_i64 << 53) + 1)).is_err());
    assert_eq!(
        transport::exact((1_i64 << 53) + 2).unwrap().to_bits(),
        0x4340_0000_0000_0001
    );
    assert_eq!(
        transport::exact(i64::MAX - 1023).unwrap().to_bits(),
        0x43df_ffff_ffff_ffff
    );
    assert_eq!(
        transport::exact(i64::MIN).unwrap().to_bits(),
        (i64::MIN as f64).to_bits()
    );
    assert_eq!(
        transport::exact(1_i64 << 53).unwrap().to_bits(),
        9_007_199_254_740_992_f64.to_bits()
    );
}

struct CancelFinal(Ctx);

#[test]
fn a_rounded_primitive_witness_cannot_hide_original_source_movement() {
    // These stored binary64 observations all round to the same primitive point
    // under 3*f_i-i. Multiplying that point by rounded 1/3 is not their inverse.
    let values = [
        f64::from_bits(0x3ff8_0000_0000_0003),
        f64::from_bits(0x3ffd_5555_5555_5558),
        f64::from_bits(0x4001_5555_5555_5557),
    ];
    let source = crystal(
        [[3., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
        values
            .map(|x| Site {
                z: 1,
                fractional: [x, 0., 0.],
            })
            .to_vec(),
    );
    let maps: Vec<_> = (0..3)
        .flat_map(|g| {
            (0..3).map(move |i| SiteImage {
                target: (g + i) % 3,
                shift: [i32::try_from((g + i) / 3).unwrap(), 0, 0],
            })
        })
        .collect();
    let ctx = Ctx::new();
    let frame = translation_frame::run(&ctx, &source, &[ID; 3], &maps, 63).unwrap();
    let prepared = transport::prepare(&ctx, &source, &frame).unwrap();
    assert_eq!(prepared.observations.len(), 2);
    for observation in &prepared.observations {
        assert_eq!(
            observation.fractional.map(f64::to_bits),
            prepared.crystal.sites()[0].fractional.map(f64::to_bits)
        );
    }
    let bounds = Settings {
        max_principal_strain: 1e-9,
        max_site_displacement: Length::bohr(0.),
        ..settings()
    };
    let primitive = super::super::run_observed(
        &ctx,
        &prepared.crystal,
        &[ID],
        &identities(1),
        &prepared.observations,
        bounds,
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        primitive
            .diagnostics()
            .max_site_displacement
            .as_bohr()
            .to_bits(),
        0_f64.to_bits()
    );
    let failure = run(&ctx, &source, &frame, &[ID], &identities(1), bounds, LIMITS).unwrap_err();
    let typed = attempt(&ctx, &source, &frame, &[ID], &identities(1), bounds, LIMITS).unwrap_err();
    assert_eq!(typed.code(), failure.code());
    assert_eq!(typed.to_string(), failure.to_string());
    assert!(
        failure
            .to_string()
            .contains("original-source displacement exceeds bound")
    );
    assert_eq!(
        source.sites()[0].fractional[0].to_bits(),
        values[0].to_bits()
    );
}

impl ProgressSink for CancelFinal {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("symmetry/joint_fit/primitive") && progress.fraction == Some(1.)
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_peak_retained_output_and_entry_final_cancellation_are_enforced() {
    let n = 8192;
    let frame_ctx = Ctx::new();
    let source = crystal(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            n
        ],
    );
    let maps = identities(n);
    let frame = translation_frame::run(&frame_ctx, &source, &[ID], &maps, u64::MAX).unwrap();
    let outer = (2 * n + 1) as u64;
    let inner = (n + 2) as u64;
    let retained = 128 * outer + 4096 + 128 * inner + 4096;
    let peak = retained + 256 * outer + 4096 + 2048 * inner + 4096;
    let ctx = Ctx::new().with_memory_limit(peak);
    let out = run(&ctx, &source, &frame, &[ID], &maps, settings(), LIMITS).unwrap();
    assert_eq!(out.source_crystal().sites().len(), n);
    assert_eq!(ctx.memory().used(), retained);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(
        run(&short, &source, &frame, &[ID], &maps, settings(), LIMITS)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for final_only in [false, true] {
        let ctx = Ctx::new().with_memory_limit(peak);
        let running = ctx
            .clone()
            .with_progress(Arc::new(CancelFinal(ctx.clone())));
        if !final_only {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            run(&running, &source, &frame, &[ID], &maps, settings(), LIMITS)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
