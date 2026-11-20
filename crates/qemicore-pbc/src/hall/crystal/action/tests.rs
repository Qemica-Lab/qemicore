use super::*;
use crate::{
    Site, hall,
    symmetry::{self, Operation},
};
use qemicore_common::units::Length;

#[test]
fn bijective_maps_must_also_obey_the_group_composition_law() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let inversion = groups.entry(2).unwrap();
    let mut maps = Vec::new();
    for op in inversion.operations() {
        if op.rotation == Operation::IDENTITY.rotation {
            maps.extend([0, 1, 2]);
        } else {
            maps.extend([1, 2, 0]);
        }
    }
    let maps: Vec<_> = maps
        .into_iter()
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    assert!(check_composition(&ctx, inversion, &maps, 3).is_err());
    assert!(bound(usize::MAX, usize::MAX, 2).is_err());
    assert_eq!(bound(192, 4, 4).unwrap(), 3072);
}

#[test]
fn image_lifts_are_exact_bounded_and_fit_the_existing_admission() {
    assert!(size_of::<SiteImage>() <= 32);
    for integer in -4..=4 {
        for residual in [-0.125, -0.0, 0.0, 0.125] {
            assert_eq!(image_shift(f64::from(integer) + residual).unwrap(), integer);
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -5., 5., 1e30] {
        assert!(image_shift(bad).is_err());
    }
}

fn generic_orbit(ctx: &Ctx, group: &Entry<'_>) -> Crystal {
    // Independent integer fixture construction. Denominator 12*997 preserves
    // reference translations exactly before the one conversion to f64.
    let modulus = 12 * 997;
    let seed = [137 * 12, 233 * 12, 419 * 12];
    let sites: Vec<_> = group
        .operations()
        .iter()
        .map(|op| Site {
            z: 14,
            fractional: std::array::from_fn(|i| {
                let numerator = (op.translation_twelfths[i] * 997
                    + (0..3).map(|j| op.rotation[i][j] * seed[j]).sum::<i32>())
                .rem_euclid(modulus);
                f64::from(numerator) / f64::from(modulus)
            }),
        })
        .collect();
    Crystal::new(
        ctx,
        Lattice::new([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

#[test]
fn all_530_reference_actions_obey_integer_image_composition() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let mut count = 0;
    for group in groups.entries() {
        let c = generic_orbit(&ctx, group);
        let (images, residual) = permutations(&ctx, &c, group, 1e-10)
            .unwrap_or_else(|e| panic!("Hall {}: {e}", group.metadata().hall_index));
        assert!(residual <= 1e-10);
        check_composition(&ctx, group, &images, c.sites().len())
            .unwrap_or_else(|e| panic!("Hall {}: {e}", group.metadata().hall_index));
        check_general_cochain(&ctx, group, &images, c.sites().len());
        count += 1;
    }
    assert_eq!(count, 530);
    // Identity lattice is only a distance ruler here. These fixtures verify
    // affine algebra, not metric symmetry or independent physical validation.
}

fn check_general_cochain(ctx: &Ctx, group: &Entry<'_>, images: &[SiteImage], n: usize) {
    let rotations: Vec<_> = group.operations().iter().map(|op| op.rotation).collect();
    let out = symmetry::lifted::run(ctx, &rotations, images, n, u64::MAX)
        .unwrap_or_else(|e| panic!("Hall {}: {e}", group.metadata().hall_index));
    let sum: [i64; 3] = std::array::from_fn(|axis| {
        group
            .operations()
            .iter()
            .map(|op| i64::from(op.translation_twelfths[axis]))
            .sum()
    });
    for (g, op) in group.operations().iter().enumerate() {
        for axis in 0..3 {
            let expected = i64::from(out.denominator()) * i64::from(op.translation_twelfths[axis])
                - sum[axis]
                + (0..3)
                    .map(|j| i64::from(op.rotation[axis][j]) * sum[j])
                    .sum::<i64>();
            assert_eq!(12 * out.translation_numerators()[g][axis], expected);
        }
    }
}

#[test]
fn nonsymmorphic_carry_cannot_be_discarded_or_replaced_by_permutations() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    // Hall 6 is P 2yb: twofold screw along b, whose square carries one cell.
    let group = groups.entry(6).unwrap();
    assert_eq!(group.metadata().hall_symbol, "P 2yb");
    let c = generic_orbit(&ctx, group);
    let (images, _) = permutations(&ctx, &c, group, 1e-10).unwrap();
    check_composition(&ctx, group, &images, c.sites().len()).unwrap();
    assert!(images.iter().any(|image| image.shift[1] != 0));
    let mut wrong = images.clone();
    for image in &mut wrong {
        image.shift = [0; 3];
    }
    // All target permutations are unchanged and still form a representation.
    let err = check_composition(&ctx, group, &wrong, c.sites().len()).unwrap_err();
    assert!(err.to_string().contains("periodic image lifts"));
    let cancelled = ctx.child("cancel-lift-check");
    cancelled.cancel_token().cancel();
    assert!(check_composition(&cancelled, group, &images, c.sites().len()).is_err());
}

#[test]
fn noisy_sites_retain_the_branch_under_rewrapping_order_and_threads() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let group = groups.entry(6).unwrap();
    let exact = generic_orbit(&ctx, group);
    let mut sites = exact.sites().to_vec();
    sites[0].fractional[0] += 1e-5;
    sites[1].fractional[2] -= 2e-5;
    let c = Crystal::new(&ctx, *exact.lattice(), [true; 3], sites.clone()).unwrap();
    let expected = permutations(&ctx, &c, group, 1e-3).unwrap();
    check_composition(&ctx, group, &expected.0, sites.len()).unwrap();
    assert!(expected.1 > 1e-6);
    assert!(permutations(&ctx, &c, group, 1e-7).is_err());
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let observed = pool.install(|| permutations(&ctx, &c, group, 1e-3).unwrap());
        assert_eq!(observed.0, expected.0);
        assert_eq!(observed.1.to_bits(), expected.1.to_bits());
    }
    for site in &mut sites {
        for (value, shift) in site.fractional.iter_mut().zip([2., -3., 4.]) {
            *value += shift;
        }
    }
    let shifted = Crystal::new(&ctx, *exact.lattice(), [true; 3], sites.clone()).unwrap();
    let shifted_maps = permutations(&ctx, &shifted, group, 1e-3).unwrap().0;
    assert_eq!(shifted_maps, expected.0);
    sites.reverse();
    let reversed = Crystal::new(&ctx, *exact.lattice(), [true; 3], sites).unwrap();
    let reversed_maps = permutations(&ctx, &reversed, group, 1e-3).unwrap().0;
    check_composition(&ctx, group, &reversed_maps, c.sites().len()).unwrap();
    for (old, new) in expected.0.chunks(2).zip(reversed_maps.chunks(2)) {
        for i in 0..2 {
            assert_eq!(new[1 - i].target, 1 - old[i].target);
            assert_eq!(new[1 - i].shift, old[i].shift);
        }
    }
}

#[test]
fn ambiguous_images_are_refused_even_when_a_bijection_exists() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let crystal = Crystal::new(
        &ctx,
        Lattice::new([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        vec![
            Site {
                z: 14,
                fractional: [0.; 3],
            },
            Site {
                z: 14,
                fractional: [1e-12, 0., 0.],
            },
        ],
    )
    .unwrap();
    symmetry::validate_group(&ctx, &crystal, &[Operation::IDENTITY], Length::bohr(1e-9)).unwrap();
    assert!(permutations(&ctx, &crystal, groups.entry(1).unwrap(), 1e-9).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
