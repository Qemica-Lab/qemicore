mod fixture;
use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

#[test]
fn shifted_sheared_noncommuting_screws_recover_exact_rational_translations() {
    for shear in [0, 5] {
        let (rotations, translations, sites, images) = fixture::screws(shear);
        if shear == 5 {
            assert!(images.iter().flat_map(|i| i.shift).any(|v| v.abs() > 4));
        }
        let ctx = Ctx::new();
        let out = run(&ctx, &rotations, &images, sites.len(), 2112).unwrap();
        assert_eq!(out.product_tests(), 2112);
        assert_eq!(out.denominator(), 8);
        // Independent exact identity using fixture translations in units 1/4000:
        // 4000*N_g = m*t_g + (R_g-I)*sum_h t_h. No solver carries are reused.
        let sum: [i64; 3] =
            std::array::from_fn(|a| translations.iter().map(|t| i64::from(t[a])).sum());
        for (g, r) in rotations.iter().enumerate() {
            for axis in 0..3 {
                let expected = 8 * i64::from(translations[g][axis]) - sum[axis]
                    + (0..3).map(|j| i64::from(r[axis][j]) * sum[j]).sum::<i64>();
                assert_eq!(4000 * out.translation_numerators()[g][axis], expected);
            }
        }
        assert!(run(&ctx, &rotations, &images, sites.len(), 2111).is_err());
    }
}

#[test]
fn recovered_affine_action_projects_noisy_sites_at_an_unknown_origin() {
    for shear in [0, 5] {
        let (rotations, _, sites, images) = fixture::screws(shear);
        let ctx = Ctx::new();
        let out = run(&ctx, &rotations, &images, sites.len(), 2112).unwrap();
        let noisy: Vec<_> = sites
            .iter()
            .enumerate()
            .map(|(i, f)| {
                std::array::from_fn(|a| {
                    f64::from(f[a]) / 4000.
                        + f64::from(u32::try_from(i * 3 + a + 1).unwrap()).sin() * 1e-4
                })
            })
            .collect();
        let projected = fixture::project(&rotations, &images, &out, &noisy);
        let twice = fixture::project(&rotations, &images, &out, &projected);
        for (a, b) in projected.iter().flatten().zip(twice.iter().flatten()) {
            assert!((a - b).abs() < 1e-10);
        }
        for (g, r) in rotations.iter().enumerate() {
            for (i, f) in projected.iter().enumerate() {
                let image = images[g * sites.len() + i];
                for axis in 0..3 {
                    let transformed = (0..3).map(|j| f64::from(r[axis][j]) * f[j]).sum::<f64>()
                        + out.translation_numerators()[g][axis] as f64 / 8.
                        - f64::from(image.shift[axis]);
                    assert!((transformed - projected[image.target][axis]).abs() < 1e-10);
                }
            }
        }
    }
}

#[test]
fn pure_translation_cosets_keep_the_nonsymmorphic_carry() {
    let (rotations, images) = fixture::cyclic(4);
    let ctx = Ctx::new();
    let out = run(&ctx, &rotations, &images, 4, 144).unwrap();
    assert_eq!(
        out.translation_numerators(),
        &[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
    );
    assert_eq!(out.denominator(), 4);
    assert_eq!(out.products()[3 * 4 + 2], 1);
    let erased: Vec<_> = images
        .iter()
        .map(|i| SiteImage {
            target: i.target,
            shift: [0; 3],
        })
        .collect();
    let abstract_action = run(&ctx, &rotations, &erased, 4, 144).unwrap();
    assert_eq!(abstract_action.translation_numerators(), &[[0; 3]; 4]);
    // This is still an algebraic action, but collapses distinct translation sites
    // under projection. Physical geometry validation must reject such a fit.
}

#[test]
fn dimensions_rotations_permutations_closure_and_site_dependent_carries_are_refused() {
    let ctx = Ctx::new();
    let (rotations, _, sites, images) = fixture::screws(5);
    let n = sites.len();
    assert!(run(&ctx, &[], &[], n, u64::MAX).is_err());
    assert!(run(&ctx, &rotations, &images, 0, u64::MAX).is_err());
    assert!(run(&ctx, &rotations, &images[..images.len() - 1], n, u64::MAX).is_err());
    assert!(run(&ctx, &rotations[1..], &images[n..], n, u64::MAX).is_err());
    assert!(run(&ctx, &rotations[..2], &images[..2 * n], n, u64::MAX).is_err());
    for value in [0, 1025, i32::MIN] {
        let mut wrong = rotations.clone();
        wrong[0][0][0] = value;
        assert!(run(&ctx, &wrong, &images, n, u64::MAX).is_err());
    }
    for target in [1, n, usize::MAX] {
        let mut wrong = images.clone();
        wrong[0].target = target;
        assert!(run(&ctx, &rotations, &wrong, n, u64::MAX).is_err());
    }
    let mut wrong = images.clone();
    wrong[n + 1].shift[2] += 1;
    assert!(
        run(&ctx, &rotations, &wrong, n, u64::MAX)
            .unwrap_err()
            .to_string()
            .contains("carry depends on site")
    );
    let duplicate = [Operation::IDENTITY.rotation; 2];
    let fixed = [SiteImage {
        target: 0,
        shift: [0; 3],
    }; 2];
    assert!(run(&ctx, &duplicate, &fixed, 1, u64::MAX).is_err());
    assert!(
        run(
            &ctx,
            &[Operation::IDENTITY.rotation; 385],
            &[fixed[0]; 385],
            1,
            u64::MAX
        )
        .is_err()
    );
    assert!(work(usize::MAX, usize::MAX).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn conversion_and_integer_operations_refuse_overflow_without_saturating() {
    assert!(size_of::<SiteImage>() <= 32);
    for bound in [4, 3074, i32::MAX] {
        for v in [-bound, -1, 0, 1, bound] {
            for residual in [-0.125, 0., 0.125] {
                assert_eq!(image_shift(f64::from(v) + residual, bound).unwrap(), v);
            }
        }
        assert!(image_shift(f64::from(bound) + 1., bound).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30] {
        assert!(image_shift(bad, i32::MAX).is_err());
    }
    assert_eq!(image_shift(-0., 0).unwrap(), 0);
    assert_eq!(image_shift(-0.5, 1).unwrap(), -1);
    assert_eq!(image_shift(0.5, 1).unwrap(), 1);
    assert!(image_shift(0., -1).is_err());
    let r = Operation::IDENTITY.rotation;
    assert!(carry(r, [i64::MAX; 3], [1; 3], [0; 3]).is_err());
    assert!(carry(r, [i64::MIN; 3], [0; 3], [1; 3]).is_err());
    assert!(carry([[2; 3]; 3], [0; 3], [i64::MAX; 3], [0; 3]).is_err());
    assert!(exact::multiply([[i32::MIN; 3]; 3], [[i32::MIN; 3]; 3]).is_err());
    let rotations = [r, [[1, 1024, 0], [0, -1, 0], [0, 0, 1]]];
    let images = [
        SiteImage {
            target: 0,
            shift: [0; 3],
        },
        SiteImage {
            target: 1,
            shift: [0; 3],
        },
        SiteImage {
            target: 1,
            shift: [i32::MAX; 3],
        },
        SiteImage {
            target: 0,
            shift: [i32::MAX; 3],
        },
    ];
    let ctx = Ctx::new();
    let out = run(&ctx, &rotations, &images, 2, 20).unwrap();
    assert_eq!(
        out.numerators[1],
        [1026 * i64::from(i32::MAX), 0, 2 * i64::from(i32::MAX)]
    );
}

#[test]
fn action_and_site_reordering_and_thread_counts_preserve_exact_results() {
    let (rotations, _, sites, images) = fixture::screws(5);
    let n = sites.len();
    let ctx = Ctx::new();
    let expected = run(&ctx, &rotations, &images, n, 2112).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let observed = pool.install(|| run(&ctx, &rotations, &images, n, 2112).unwrap());
        assert_eq!(observed.numerators, expected.numerators);
        assert_eq!(observed.products, expected.products);
    }
    let reversed_rotations: Vec<_> = rotations.iter().copied().rev().collect();
    let reversed_images: Vec<_> = images
        .chunks(n)
        .rev()
        .flat_map(|row| {
            row.iter().rev().map(|i| SiteImage {
                target: n - 1 - i.target,
                shift: i.shift,
            })
        })
        .collect();
    let reordered = run(&ctx, &reversed_rotations, &reversed_images, n, 2112).unwrap();
    assert_eq!(
        reordered.numerators,
        expected
            .numerators
            .iter()
            .copied()
            .rev()
            .collect::<Vec<_>>()
    );
    let m = rotations.len();
    for g in 0..m {
        for h in 0..m {
            assert_eq!(
                reordered.products[g * m + h],
                m - 1 - expected.products[(m - 1 - g) * m + (m - 1 - h)]
            );
        }
    }
    let gauges: Vec<_> = (0..n)
        .map(|i| {
            let i = i32::try_from(i).unwrap();
            [50 * i, -31 * i, 17 * i]
        })
        .collect();
    let mut transported = images.clone();
    for (g, r) in rotations.iter().enumerate() {
        for i in 0..n {
            let image = &mut transported[g * n + i];
            for axis in 0..3 {
                image.shift[axis] += (0..3).map(|j| r[axis][j] * gauges[i][j]).sum::<i32>()
                    - gauges[image.target][axis];
            }
        }
    }
    let regauged = run(&ctx, &rotations, &transported, n, 2112).unwrap();
    assert_eq!(regauged.numerators, expected.numerators);
    assert_eq!(regauged.products, expected.products);
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("symmetry/lifted") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn admitted_output_is_retained_and_final_cancellation_releases_every_reservation() {
    let m = 192;
    let (rotations, images) = fixture::cyclic(m);
    let scratch = 32 * (m * m + m + 16 * m) + 4096;
    let retained = 32 * (m * m + m) + 4096;
    let exact = u64::try_from(scratch + retained).unwrap();
    let short = Ctx::new().with_memory_limit(exact - 1);
    assert_eq!(
        run(&short, &rotations, &images, m, u64::MAX)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(exact);
    let out = run(&ctx, &rotations, &images, m, u64::MAX).unwrap();
    assert_eq!(ctx.memory().used(), u64::try_from(retained).unwrap());
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    let cancelling = ctx
        .clone()
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    let (small_r, small_i) = fixture::cyclic(4);
    assert_eq!(
        run(&cancelling, &rotations, &images, m, u64::MAX)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        run(&ctx, &small_r, &small_i, 4, 144).unwrap_err().code(),
        "CANCELLED"
    );
}
