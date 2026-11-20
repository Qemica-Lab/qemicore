use super::*;
use crate::{Lattice, Site, symmetry::Operation};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;
mod observations;
mod screws;
mod witness_checks;

const LIMITS: Limits = Limits {
    iterations: 2000,
    products: 1_000_000,
};
fn settings() -> Settings {
    Settings {
        max_principal_strain: 0.25,
        max_site_displacement: Length::bohr(0.1),
        validation_tolerance: Length::bohr(1e-9),
    }
}
fn crystal(rows: [[f64; 3]; 3], positions: &[[f64; 3]]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        positions
            .iter()
            .map(|&fractional| Site { z: 1, fractional })
            .collect(),
    )
    .unwrap()
}
fn images(n: usize, m: usize) -> Vec<SiteImage> {
    (0..m)
        .flat_map(|g| {
            (0..n).map(move |i| SiteImage {
                target: (i + g) % n,
                shift: [0; 3],
            })
        })
        .collect()
}
fn quarter_turns() -> Vec<[[i32; 3]; 3]> {
    vec![
        Operation::IDENTITY.rotation,
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    ]
}

#[test]
fn identity_preserves_exact_dyadic_source_with_zero_bounds() {
    let c = crystal(
        [[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]],
        &[[0.25, 0.125, 0.375]],
    );
    let before = c.content_hash(&Ctx::new()).unwrap();
    let ctx = Ctx::new();
    let fitted = run(
        &ctx,
        &c,
        &[Operation::IDENTITY.rotation],
        &images(1, 1),
        Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
            ..settings()
        },
        LIMITS,
    )
    .unwrap();
    assert_eq!(fitted.crystal().content_hash(&ctx).unwrap(), before);
    assert_eq!(c.content_hash(&ctx).unwrap(), before);
    assert_eq!(fitted.diagnostics().iterations, 1);
    assert_eq!(fitted.diagnostics().products, 3);
    assert_eq!(
        fitted.fractional_corrections()[0].map(f64::to_bits),
        [0_f64.to_bits(); 3]
    );
}

#[test]
fn joint_metric_and_shifted_motif_pass_independent_original_frame_checks() {
    let positions = [
        [0.55, 0.325, 0.5],
        [0.05, 0.425, 0.5],
        [-0.05, -0.075, 0.5],
        [0.45, -0.175, 0.5],
    ];
    let mut noisy = positions;
    noisy[0][0] += 0.01;
    let c = crystal([[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]], &noisy);
    let before = c.content_hash(&Ctx::new()).unwrap();
    let ctx = Ctx::new();
    let rotations = quarter_turns();
    let fitted = run(&ctx, &c, &rotations, &images(4, 4), settings(), LIMITS).unwrap();
    assert_eq!(c.content_hash(&ctx).unwrap(), before);
    let rows = fitted.crystal().lattice().vectors_bohr();
    assert!((rows[0][0] - rows[1][1]).abs() < 1e-10);
    assert!((rows[0][0] - 3.394_112_549_695_428).abs() < 1e-10);
    for (g, r) in rotations.iter().enumerate() {
        for (i, site) in fitted.crystal().sites().iter().enumerate() {
            let target = fitted.crystal().sites()[(i + g) % 4].fractional;
            let transformed = math::vector(r.map(|v| v.map(f64::from)), site.fractional);
            let delta =
                std::array::from_fn(|a| transformed[a] + fitted.translations()[g][a] - target[a]);
            let p = fitted.crystal().lattice().cartesian(delta).unwrap();
            assert!(p.x.hypot(p.y).hypot(p.z) < 1e-9);
        }
    }
    assert!(fitted.diagnostics().max_site_displacement.as_bohr() <= 0.1);
}

#[test]
fn origin_feasibility_is_not_replaced_by_centroid_projection() {
    let mut sites = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    for (i, p) in sites.iter_mut().enumerate() {
        p[0] += if i < 4 { 0.01 } else { -0.01 };
    }
    let c = crystal(math::IDENTITY, &sites);
    let rotations = [
        Operation::IDENTITY.rotation,
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ];
    let maps: Vec<_> = (0..2)
        .flat_map(|g| {
            (0..6).map(move |i| SiteImage {
                target: if g == 0 { i } else { i ^ 1 },
                shift: [0; 3],
            })
        })
        .collect();
    let ctx = Ctx::new();
    let s = Settings {
        max_principal_strain: 0.01,
        max_site_displacement: Length::bohr(0.012),
        ..settings()
    };
    assert!(
        run(
            &ctx,
            &c,
            &rotations,
            &maps,
            s,
            Limits {
                iterations: 1,
                ..LIMITS
            }
        )
        .is_err()
    );
    let result = run(&ctx, &c, &rotations, &maps, s, LIMITS).unwrap();
    assert!(result.diagnostics().iterations > 1);
    assert!(result.diagnostics().max_site_displacement.as_bohr() <= 0.012);
    assert!(result.origin()[0].abs() < 0.003);
}

#[test]
fn invalid_controls_species_and_duplicate_affine_actions_are_refused() {
    let c = crystal(math::IDENTITY, &[[0.; 3]]);
    for s in [
        Settings {
            max_principal_strain: f64::NAN,
            ..settings()
        },
        Settings {
            max_site_displacement: Length::bohr(-1.),
            ..settings()
        },
        Settings {
            validation_tolerance: Length::bohr(0.),
            ..settings()
        },
    ] {
        assert!(
            run(
                &Ctx::new(),
                &c,
                &[Operation::IDENTITY.rotation],
                &images(1, 1),
                s,
                LIMITS
            )
            .is_err()
        );
    }
    for limit in [
        Limits {
            iterations: 0,
            ..LIMITS
        },
        Limits {
            products: 2,
            ..LIMITS
        },
    ] {
        assert!(
            run(
                &Ctx::new(),
                &c,
                &[Operation::IDENTITY.rotation],
                &images(1, 1),
                settings(),
                limit
            )
            .is_err()
        );
    }
    let c = crystal(math::IDENTITY, &[[0.; 3], [0.5, 0., 0.]]);
    let maps = images(2, 2);
    assert!(
        run(
            &Ctx::new(),
            &c,
            &[Operation::IDENTITY.rotation; 2],
            &maps,
            settings(),
            LIMITS
        )
        .is_err()
    );
    let mixed = Crystal::new(
        &Ctx::new(),
        *c.lattice(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 2,
                fractional: [0.5, 0., 0.],
            },
        ],
    )
    .unwrap();
    let r = [
        Operation::IDENTITY.rotation,
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ];
    assert!(run(&Ctx::new(), &mixed, &r, &maps, settings(), LIMITS).is_err());
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("symmetry/joint_fit") && progress.fraction == Some(1.) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_final_and_large_scratch_refusals_release_memory() {
    let c = crystal(math::IDENTITY, &[[0.; 3]]);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        run(
            &ctx,
            &c,
            &[Operation::IDENTITY.rotation],
            &images(1, 1),
            settings(),
            LIMITS
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    let ctx = Ctx::new();
    let running = ctx
        .clone()
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    assert_eq!(
        run(
            &running,
            &c,
            &[Operation::IDENTITY.rotation],
            &images(1, 1),
            settings(),
            LIMITS
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let c = crystal(math::IDENTITY, &vec![[0.; 3]; 1024]);
    let ctx = Ctx::new().with_memory_limit(0);
    assert_eq!(
        run(
            &ctx,
            &c,
            &[Operation::IDENTITY.rotation],
            &images(1024, 1),
            settings(),
            LIMITS
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn psd_projection_checks_all_matrix_channels_without_accepting_small_steps() {
    let block = [
        [1., 0., 0., 0.],
        [0., -2., 0., 0.],
        [0., 0., 3., 0.],
        [0., 0., 0., -4.],
    ];
    let actual = math::psd(&Ctx::new(), block).unwrap();
    let expected = [
        [1., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 3., 0.],
        [0., 0., 0., 0.],
    ];
    assert_eq!(
        actual.map(|r| r.map(f64::to_bits)),
        expected.map(|r| r.map(f64::to_bits))
    );
    let mut bad = block;
    bad[3][2] = f64::NAN;
    assert!(math::psd(&Ctx::new(), bad).is_err());
}

#[test]
fn nonzero_translation_carries_preserve_original_image_branch() {
    let c = crystal(math::IDENTITY, &[[0.1, 0., 0.], [0.62, 0., 0.]]);
    let mut maps = images(2, 2);
    maps[3].shift = [1, 0, 0];
    let ctx = Ctx::new();
    let out = run(
        &ctx,
        &c,
        &[Operation::IDENTITY.rotation; 2],
        &maps,
        Settings {
            max_site_displacement: Length::bohr(0.02),
            ..settings()
        },
        LIMITS,
    )
    .unwrap();
    assert!((out.translations()[1][0] - 0.5).abs() < 1e-14);
    let sites = out.crystal().sites();
    assert!((sites[1].fractional[0] - sites[0].fractional[0] - 0.5).abs() < 1e-14);
    assert!(out.diagnostics().max_site_displacement.as_bohr() <= 0.02);
}

fn integer_product(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[test]
fn sheared_left_handed_fits_and_thread_counts_keep_validated_results() {
    let positions = [
        [0.55, 0.325, 0.5],
        [0.05, 0.425, 0.5],
        [-0.05, -0.075, 0.5],
        [0.45, -0.175, 0.5],
    ];
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            let p = [[hand, shear, 0], [0, 1, 0], [0, 0, 1]];
            let inverse = [[hand, -hand * shear, 0], [0, 1, 0], [0, 0, 1]];
            let rotations: Vec<_> = quarter_turns()
                .iter()
                .map(|&r| integer_product(integer_product(inverse, r), p))
                .collect();
            let fractional: Vec<_> = positions
                .iter()
                .map(|&f| math::vector(inverse.map(|r| r.map(f64::from)), f))
                .collect();
            let c = crystal(
                [
                    [3. * f64::from(hand), 0., 0.],
                    [3. * f64::from(shear), 4., 0.],
                    [0., 0., 5.],
                ],
                &fractional,
            );
            let mut reference = None;
            for threads in [1, 2, 8] {
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let result =
                            run(&ctx, &c, &rotations, &images(4, 4), settings(), LIMITS).unwrap();
                        assert_eq!(
                            result.crystal().lattice().is_right_handed(),
                            c.lattice().is_right_handed()
                        );
                        (
                            result.crystal().content_hash(&ctx).unwrap(),
                            result.diagnostics(),
                        )
                    });
                if let Some(expected) = &reference {
                    assert_eq!(&actual, expected);
                } else {
                    reference = Some(actual);
                }
            }
        }
    }
}

#[test]
fn exact_and_one_byte_short_scratch_admission_release_reservations() {
    let n = 512;
    let c = crystal(math::IDENTITY, &vec![[0.; 3]; n]);
    let maps = images(n, 1);
    let bytes = 2048 * (n as u64 + 2) + 4096;
    let exact = Ctx::new().with_memory_limit(bytes);
    let out = run(
        &exact,
        &c,
        &[Operation::IDENTITY.rotation],
        &maps,
        settings(),
        LIMITS,
    )
    .unwrap();
    assert_eq!(out.crystal().sites().len(), n);
    drop(out);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(
            &short,
            &c,
            &[Operation::IDENTITY.rotation],
            &maps,
            settings(),
            LIMITS
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn affine_projection_is_idempotent_and_frobenius_orthogonal() {
    let c = crystal(
        [[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]],
        &[
            [0.55, 0.325, 0.5],
            [0.05, 0.425, 0.5],
            [-0.05, -0.075, 0.5],
            [0.45, -0.175, 0.5],
        ],
    );
    let rotations = quarter_turns();
    let maps = images(4, 4);
    let ctx = Ctx::new();
    let resolution = lifted::run(&ctx, &rotations, &maps, 4, LIMITS.products).unwrap();
    let frame = Frame::new(&ctx, &c, &rotations, &maps, &resolution, settings()).unwrap();
    let mut a = frame.embed(&ctx, frame.initial, &frame.source).unwrap();
    let mut b = a.clone();
    for k in 0..a.len() {
        for i in 0..4 {
            for j in 0..4 {
                a[k][i][j] += (k + 2 * i + j) as f64 / 37.;
                b[k][i][j] -= (2 * k + i + 3 * j) as f64 / 53.;
            }
        }
    }
    let pa = frame.project(&ctx, &a).unwrap();
    let pb = frame.project(&ctx, &b).unwrap();
    let twice = frame.project(&ctx, &pa.blocks).unwrap();
    let mut terms = Vec::new();
    for (k, block) in a.iter().enumerate() {
        for (i, row) in block.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert!((pa.blocks[k][i][j] - twice.blocks[k][i][j]).abs() < 1e-10);
                terms
                    .push((value - pa.blocks[k][i][j]) * (pb.blocks[k][i][j] - pa.blocks[k][i][j]));
            }
        }
    }
    assert!(qemicore_tensor::reduce::sum(&terms).abs() < 1e-9);
}
