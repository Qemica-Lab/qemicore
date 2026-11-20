use super::*;
use crate::{Lattice, Site};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

mod classification;

fn crystal(species: &[u32]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new([
            [Length::bohr(3.), Length::bohr(0.), Length::bohr(0.)],
            [Length::bohr(0.), Length::bohr(4.), Length::bohr(0.)],
            [Length::bohr(0.), Length::bohr(0.), Length::bohr(5.)],
        ])
        .unwrap(),
        [true; 3],
        species
            .iter()
            .enumerate()
            .map(|(i, &z)| Site {
                z,
                fractional: [i as f64 / 17., -0.125, 0.375],
            })
            .collect(),
    )
    .unwrap()
}

fn points(d: [usize; 3]) -> Vec<[usize; 3]> {
    (0..d[0])
        .flat_map(|x| (0..d[1]).flat_map(move |y| (0..d[2]).map(move |z| [x, y, z])))
        .collect()
}

fn product_group(d: [usize; 3], copies: usize) -> (Vec<[[i32; 3]; 3]>, Vec<SiteImage>) {
    let p = points(d);
    let k = p.len();
    let mut images = Vec::new();
    for g in &p {
        for c in 0..copies {
            for f in &p {
                let next: [usize; 3] = std::array::from_fn(|a| (g[a] + f[a]) % d[a]);
                images.push(SiteImage {
                    target: c * k + p.iter().position(|v| *v == next).unwrap(),
                    shift: std::array::from_fn(|a| i32::try_from((g[a] + f[a]) / d[a]).unwrap()),
                });
            }
        }
    }
    (vec![Operation::IDENTITY.rotation; k], images)
}

#[test]
fn cyclic_and_noncyclic_subgroups_keep_every_source_observation() {
    for dimensions in [
        [1, 1, 1],
        [2, 1, 1],
        [3, 1, 1],
        [2, 2, 1],
        [2, 3, 1],
        [2, 2, 2],
        [3, 3, 3],
    ] {
        let k = dimensions.iter().product::<usize>();
        let (rotations, images) = product_group(dimensions, 2);
        let species: Vec<_> = (0..2 * k).map(|i| if i < k { 1 } else { 8 }).collect();
        let crystal = crystal(&species);
        let ctx = Ctx::new();
        let hash = crystal.content_hash(&ctx).unwrap();
        let work = (k * k * (4 * k + 1)) as u64;
        let frame = run(&ctx, &crystal, &rotations, &images, work).unwrap();
        assert_eq!(frame.multiplicity(), u32::try_from(k).unwrap());
        assert_eq!(frame.product_tests(), work);
        assert_eq!(frame.representatives(), &[0, k]);
        assert_eq!(
            frame.mapping(),
            (0..2 * k).map(|i| i / k).collect::<Vec<_>>()
        );
        assert_eq!(
            frame.coordinate_transform(),
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j {
                i64::try_from(dimensions[i]).unwrap()
            } else {
                0
            }))
        );
        assert_eq!(
            frame.numerator(),
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j {
                i64::try_from(k / dimensions[i]).unwrap()
            } else {
                0
            }))
        );
        let expected: Vec<_> = points(dimensions)
            .iter()
            .cycle()
            .take(2 * k)
            .map(|p| p.map(|v| i64::try_from(v).unwrap()))
            .collect();
        assert_eq!(frame.primitive_images(), expected);
        assert_eq!(crystal.content_hash(&ctx).unwrap(), hash);
        // Deliberately nonsymmetric input positions above are neither inspected
        // nor silently replaced by a fitted or representative-only crystal.
        assert!(run(&ctx, &crystal, &rotations, &images, work - 1).is_err());
    }
}

#[test]
fn integer_gauges_shears_handedness_and_operation_order_are_exact() {
    let d = [2, 3, 1];
    let p = points(d);
    let k = p.len();
    let crystal = crystal(&vec![1; k]);
    let (rotations, source) = product_group(d, 1);
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            let transform = [[hand, shear, 0], [0, 1, 0], [0, 0, 1]];
            let apply = |v: [i32; 3]| {
                transform.map(|r| r.into_iter().zip(v).map(|(a, b)| a * b).sum::<i32>())
            };
            let gauge = |i: usize| {
                let i = i32::try_from(i).unwrap();
                [i - 2, 2 * (i % 3) - 1, -i]
            };
            let mut images = source.clone();
            for (g, block) in images.chunks_mut(k).enumerate() {
                for (i, lift) in block.iter_mut().enumerate() {
                    let shifted = apply(lift.shift);
                    lift.shift = std::array::from_fn(|a| {
                        shifted[a] + gauge(i)[a] - gauge(lift.target)[a]
                            + i32::try_from(g).unwrap() * (i32::try_from(a).unwrap() + 1)
                    });
                }
            }
            // Global operation translations are deliberately unwrapped; the
            // lattice may use residues, but per-site transport must not.
            images = images.chunks(k).rev().flatten().copied().collect();
            let ctx = Ctx::new();
            let frame = run(&ctx, &crystal, &rotations, &images, u64::MAX).unwrap();
            for (i, point) in p.iter().enumerate() {
                let raw = point.map(|v| i32::try_from(v).unwrap());
                let scaled = apply(std::array::from_fn(|a| {
                    raw[a] * i32::try_from(k / d[a]).unwrap()
                }));
                let relative: [i64; 3] = std::array::from_fn(|a| {
                    i64::from(scaled[a] + i32::try_from(k).unwrap() * (gauge(i)[a] - gauge(0)[a]))
                });
                let expected = frame.coordinate_transform().map(|r| {
                    let numerator = dot(r, relative).unwrap();
                    assert_eq!(numerator % k as i128, 0);
                    i64::try_from(numerator / k as i128).unwrap()
                });
                assert_eq!(frame.primitive_images()[i], expected);
            }
        }
    }
}

#[test]
fn point_operations_do_not_inflate_the_translation_order() {
    // Dihedral action on three equally spaced sites: g=(sign, offset).
    let mut rotations = Vec::new();
    let mut images = Vec::new();
    for sign in [1_i32, -1] {
        for offset in 0_i32..3 {
            rotations.push([[sign, 0, 0], [0, 1, 0], [0, 0, 1]]);
            for i in 0_i32..3 {
                let x = sign * i + offset;
                images.push(SiteImage {
                    target: x.rem_euclid(3) as usize,
                    shift: [x.div_euclid(3), 0, 0],
                });
            }
        }
    }
    let ctx = Ctx::new();
    let c = crystal(&[1; 3]);
    let out = run(&ctx, &c, &rotations, &images, 252).unwrap();
    assert_eq!(out.multiplicity(), 3);
    assert_eq!(out.translation_operations(), &[0, 1, 2]);
    assert_eq!(out.primitive_images(), &[[0, 0, 0], [1, 0, 0], [2, 0, 0]]);
}

#[test]
fn malformed_nonfaithful_species_and_nonbulk_inputs_are_refused() {
    let ctx = Ctx::new();
    let c = crystal(&[1; 2]);
    let (rotations, images) = product_group([2, 1, 1], 1);
    let mut erased = images.clone();
    for lift in &mut erased {
        lift.shift = [0; 3];
    }
    // The abstract lifted resolver accepts this collapsed action; a faithful
    // translation frame must not reduce it to a bogus primitive cell.
    assert!(lifted::run(&ctx, &rotations, &erased, 2, u64::MAX).is_ok());
    assert!(
        run(&ctx, &c, &rotations, &erased, u64::MAX)
            .unwrap_err()
            .to_string()
            .contains("not faithful")
    );
    assert!(run(&ctx, &crystal(&[1, 8]), &rotations, &images, u64::MAX).is_err());
    assert!(run(&ctx, &c, &rotations, &images[..3], u64::MAX).is_err());
    assert!(run(&ctx, &c, &[], &[], u64::MAX).is_err());
    let partial =
        Crystal::new(&ctx, *c.lattice(), [true, true, false], c.sites().to_vec()).unwrap();
    assert!(run(&ctx, &partial, &rotations, &images, u64::MAX).is_err());
}

#[test]
fn exact_division_index_and_overflow_guards_refuse_bad_frames() {
    assert!(divide(1, 2).is_err());
    assert!(divide(1, 0).is_err());
    assert!(divide(i128::MAX, 1).is_err());
    assert!(inverse_frame([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 2).is_err());
    assert!(inverse_frame([[1, 0, 0], [0, 1, 0], [0, 0, 4]], 2).is_err());
    assert!(inverse_frame([[i64::MAX; 3]; 3], 1).is_err());
    assert!(dot([i64::MIN; 3], [i64::MIN; 3]).is_err());
    assert!(image([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 0, 0], [0; 3], 2).is_err());
}

struct CancelFinal(Ctx);

#[test]
fn source_reordering_and_thread_counts_keep_exact_orbit_gauges() {
    let order = [3, 0, 2, 1];
    let (rotations, old_images) = product_group([2, 1, 1], 2);
    let mut images = Vec::new();
    for block in old_images.chunks(4) {
        for &old in &order {
            images.push(SiteImage {
                target: order
                    .iter()
                    .position(|&index| index == block[old].target)
                    .unwrap(),
                shift: block[old].shift,
            });
        }
    }
    let c = crystal(&[8, 1, 8, 1]);
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let out = run(&ctx, &c, &rotations, &images, 36).unwrap();
                assert_eq!(out.mapping(), &[0, 1, 0, 1]);
                assert_eq!(out.representatives(), &[0, 1]);
                assert_eq!(
                    out.coordinate_transform(),
                    [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
                );
                assert_eq!(out.numerator(), [[1, 0, 0], [0, 2, 0], [0, 0, 2]]);
                assert_eq!(
                    out.primitive_images(),
                    &[[0, 0, 0], [0, 0, 0], [-1, 0, 0], [1, 0, 0]]
                );
            });
    }
}

#[test]
fn transported_observations_expose_representative_only_double_displacement() {
    let ctx = Ctx::new();
    let lattice =
        Lattice::new([[6., 0., 0.], [0., 4., 0.], [0., 0., 5.]].map(|r| r.map(Length::bohr)))
            .unwrap();
    let c = Crystal::new(
        &ctx,
        lattice,
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [1. / 128., 0., 0.],
            },
            Site {
                z: 1,
                fractional: [0.5 - 1. / 128., 0., 0.],
            },
        ],
    )
    .unwrap();
    let (rotations, images) = product_group([2, 1, 1], 1);
    let out = run(&ctx, &c, &rotations, &images, 20).unwrap();
    let observations: Vec<_> = c
        .sites()
        .iter()
        .zip(out.primitive_images())
        .map(|(site, image)| {
            out.coordinate_transform()[0]
                .iter()
                .zip(site.fractional)
                .map(|(&a, f)| a as f64 * f)
                .sum::<f64>()
                - image[0] as f64
        })
        .collect();
    assert_eq!(out.mapping(), &[0, 0]);
    assert_eq!(observations, [1. / 64., -1. / 64.]);
    let bound = 3_f64 / 64.;
    for observation in &observations {
        assert_eq!((3. * observation).abs().to_bits(), bound.to_bits());
    }
    assert_eq!(
        (3. * (observations[0] - observations[1]).abs()).to_bits(),
        (2. * bound).to_bits()
    );
}

impl ProgressSink for CancelFinal {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("symmetry/translation_frame") && progress.fraction == Some(1.) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_peak_retained_output_and_cancellation_release_memory() {
    let n = 8192;
    let c = crystal(&vec![1; n]);
    let images: Vec<_> = (0..n)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let rotations = [Operation::IDENTITY.rotation];
    let count = (n + 2) as u64;
    let retained = 128 * count + 4096;
    let peak = 256 * count + 4096 + retained;
    let ctx = Ctx::new().with_memory_limit(peak);
    let out = run(&ctx, &c, &rotations, &images, u64::MAX).unwrap();
    assert_eq!(out.representatives().len(), n);
    assert_eq!(ctx.memory().used(), retained);
    drop(out);
    assert_eq!(ctx.memory().used(), 0);
    for bytes in [0, peak - 1] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        assert_eq!(
            run(&ctx, &c, &rotations, &images, u64::MAX)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(peak);
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &c, &rotations, &images, u64::MAX)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak);
    let running = ctx
        .clone()
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    assert_eq!(
        run(&running, &c, &rotations, &images, u64::MAX)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
