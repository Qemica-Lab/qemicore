use super::*;
use crate::symmetry::{
    Operation, action_groups, candidates, lifted::SiteImage, primitive_search, translation_frame,
};

#[test]
fn a_full_group_witness_validates_a_translation_attempt_that_exhausted_its_iteration() {
    let ctx = Ctx::new();
    let source = observations(&ctx);
    let identity: Vec<_> = (0..12)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let frame = translation_frame::run(
        &ctx,
        &source,
        &[Operation::IDENTITY.rotation],
        &identity,
        25,
    )
    .unwrap();
    let settings = Settings {
        max_principal_strain: 1e-6,
        max_site_displacement: Length::bohr(0.00101),
        validation_tolerance: Length::bohr(1e-8),
    };
    let candidates = primitive_search::run(
        &ctx,
        &source,
        &frame,
        action_groups::Settings {
            max_principal_strain: settings.max_principal_strain,
            max_site_displacement: settings.max_site_displacement,
        },
        action_groups::Limits {
            rotations: candidates::Limits {
                vector_trials: 1_000_000,
                rotation_trials: 1_000_000,
            },
            site_pairs: 1_000_000,
            image_trials: 1_000_000,
            bijection_trials: 1_000_000,
            actions: 128,
            extension_trials: 1_000_000,
            product_work: 10_000_000,
            groups: 256,
        },
    )
    .unwrap();
    let translation =
        affine_canonical::run(&ctx, &source, &candidates, group(&candidates, 3, 0), FORMS).unwrap();
    let full =
        affine_canonical::run(&ctx, &source, &candidates, group(&candidates, 6, 1), FORMS).unwrap();
    let row_limits = affine_canonical::constraints::Limits {
        max_rows: 10_000,
        max_reductions: 100_000,
    };
    let translation_rows =
        affine_canonical::constraints::run(&ctx, &translation, row_limits).unwrap();
    let full_rows = affine_canonical::constraints::run(&ctx, &full, row_limits).unwrap();
    let limits = source::Limits {
        iterations: 1,
        products: 1000,
        projector: affine_canonical::constraints::projector::Limits {
            max_coordinates: 36,
            max_rank: 36,
        },
    };
    assert!(matches!(
        source::attempt(&ctx, &source, &translation_rows, settings, limits).unwrap(),
        source::Attempt::Unresolved(source::IterationExhaustion {
            iterations: 1,
            products: 225
        })
    ));
    let source::Attempt::Fitted(donor) =
        source::attempt(&ctx, &source, &full_rows, settings, limits).unwrap()
    else {
        panic!("one-cycle full-group witness")
    };
    let before = donor.crystal().content_hash(&ctx).unwrap();
    let Outcome::Validated(recovered) =
        run(&ctx, &source, donor.crystal(), &translation, settings, 225).unwrap()
    else {
        panic!("stored donor validates the unresolved translation target")
    };
    assert!(std::ptr::eq(recovered.crystal(), donor.crystal()));
    assert_eq!(recovered.diagnostics().products, 225);
    assert_eq!(donor.diagnostics().iterations, 1);
    assert_eq!(donor.crystal().content_hash(&ctx).unwrap(), before);
    // Independent Cartesian movements from every original observation, rather
    // than acceptance based on the validator's diagnostic fields alone.
    for (old, fitted) in source.sites().iter().zip(recovered.crystal().sites()) {
        let delta = std::array::from_fn(|a| fitted.fractional[a] - old.fractional[a]);
        let cart = recovered.crystal().lattice().cartesian(delta).unwrap();
        assert!(cart.x.hypot(cart.y).hypot(cart.z) <= settings.max_site_displacement.as_bohr());
    }
}

fn observations(ctx: &Ctx) -> Crystal {
    // Four three-site translation orbits. Each +/- pair shares a signed error
    // pattern; the second species has the opposite one. Subgroup means need
    // 4d/3 movement, whereas common-origin inversion cancels those mean errors.
    let mut sites = Vec::new();
    for (orbit, seed) in [0.07, -0.07, 0.14, -0.14].into_iter().enumerate() {
        for image in 0..3 {
            let sign = if image == 0 { -1. } else { 1. };
            let error = 0.001 * sign * if orbit < 2 { 1. } else { -1. };
            sites.push(Site {
                z: if orbit < 2 { 1 } else { 2 },
                fractional: [seed + f64::from(image) / 3. + error, 0., 0.],
            });
        }
    }
    Crystal::new(
        ctx,
        Lattice::new([[1., 0., 0.], [0.23, 2., 0.], [0.17, 0.31, 4.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}
