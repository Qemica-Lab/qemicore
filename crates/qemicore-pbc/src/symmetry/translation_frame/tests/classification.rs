use super::*;

fn same_frame(left: &Frame<'_>, right: &Frame<'_>) {
    assert_eq!(left.numerator(), right.numerator());
    assert_eq!(left.coordinate_transform(), right.coordinate_transform());
    assert_eq!(left.multiplicity(), right.multiplicity());
    assert_eq!(
        left.translation_operations(),
        right.translation_operations()
    );
    assert_eq!(left.representatives(), right.representatives());
    assert_eq!(left.mapping(), right.mapping());
    assert_eq!(left.primitive_images(), right.primitive_images());
    assert_eq!(left.product_tests(), right.product_tests());
}

#[test]
fn accepted_frames_match_existing_api_and_threads() {
    for dimensions in [[1, 1, 1], [3, 1, 1], [2, 2, 1]] {
        let k = dimensions.iter().product::<usize>();
        let source = crystal(
            &(0..2 * k)
                .map(|i| if i < k { 1 } else { 8 })
                .collect::<Vec<_>>(),
        );
        let (rotations, images) = product_group(dimensions, 2);
        let reference_ctx = Ctx::new();
        let reference = run(&reference_ctx, &source, &rotations, &images, u64::MAX).unwrap();
        let hash = source.content_hash(&reference_ctx).unwrap();
        for threads in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let Candidate::Frame(frame) = classify(
                        &ctx,
                        &source,
                        &rotations,
                        &images,
                        reference.product_tests(),
                    )
                    .unwrap() else {
                        panic!("accepted action was rejected");
                    };
                    same_frame(&frame, &reference);
                    assert_eq!(source.content_hash(&ctx).unwrap(), hash);
                });
        }
    }
}

#[test]
fn exact_rejection_witnesses_preserve_legacy_errors() {
    let ctx = Ctx::new();
    let (rotations, mut images) = product_group([2, 1, 1], 1);
    for lift in &mut images {
        lift.shift = [0; 3];
    }
    let source = crystal(&[1; 2]);
    let Candidate::Rejected(rejection) = classify(&ctx, &source, &rotations, &images, 20).unwrap()
    else {
        panic!("collapsed translations admitted");
    };
    assert_eq!(
        rejection,
        Rejection::DuplicateTranslation {
            first_operation: 0,
            second_operation: 1,
            residue: [0; 3],
            denominator: 2,
        }
    );
    assert_eq!(
        run(&ctx, &source, &rotations, &images, 20)
            .unwrap_err()
            .to_string(),
        rejection.into_error().to_string()
    );

    // A valid C2 permutation action on three sites cannot be free. No geometry
    // is read and no claim about a different physical group is justified.
    let source = crystal(&[1; 3]);
    let images: Vec<_> = [0, 1, 2, 1, 0, 2]
        .into_iter()
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let Candidate::Rejected(rejection) = classify(&ctx, &source, &rotations, &images, 28).unwrap()
    else {
        panic!("nondivisible site count admitted");
    };
    assert_eq!(
        rejection,
        Rejection::SiteCount {
            site_count: 3,
            translation_order: 2
        }
    );
    assert_eq!(
        run(&ctx, &source, &rotations, &images, 28)
            .unwrap_err()
            .to_string(),
        rejection.into_error().to_string()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn duplicate_witness_uses_exact_residue_and_supplied_operation_indices() {
    // C4 acts on four labels, but its translation cochain factors through C2.
    // Put the two half-integer translations first: their shared residue is 2/4,
    // not zero, and operation indices must refer to this reordered input.
    let source = crystal(&[1; 4]);
    let rotations = [Operation::IDENTITY.rotation; 4];
    let images: Vec<_> = [1_usize, 3, 0, 2]
        .into_iter()
        .flat_map(|g| {
            (0..4).map(move |i| SiteImage {
                target: (i + g) % 4,
                shift: [i32::try_from(2 * ((i + g) / 4)).unwrap(), 0, 0],
            })
        })
        .collect();
    let ctx = Ctx::new();
    let resolved = lifted::run(&ctx, &rotations, &images, 4, 144).unwrap();
    assert_eq!(resolved.translation_numerators()[0], [2, 0, 0]);
    assert_eq!(resolved.translation_numerators()[1], [6, 0, 0]);
    let Candidate::Rejected(rejection) = classify(&ctx, &source, &rotations, &images, 144).unwrap()
    else {
        panic!("nonfaithful reordered action admitted");
    };
    assert_eq!(
        rejection,
        Rejection::DuplicateTranslation {
            first_operation: 0,
            second_operation: 1,
            residue: [2, 0, 0],
            denominator: 4,
        }
    );
}

#[test]
fn input_and_resource_errors_are_not_rejection_certificates() {
    let ctx = Ctx::new();
    let source = crystal(&[1; 2]);
    let (rotations, images) = product_group([2, 1, 1], 1);
    let wrong_species = crystal(&[1, 8]);
    let partial = Crystal::new(
        &ctx,
        *source.lattice(),
        [true, true, false],
        source.sites().to_vec(),
    )
    .unwrap();
    for (source, images, work) in [
        (&source, &images[..3], 20),
        (&source, &images[..], 19),
        (&wrong_species, &images[..], 20),
        (&partial, &images[..], 20),
    ] {
        let legacy = run(&ctx, source, &rotations, images, work).unwrap_err();
        let classified = classify(&ctx, source, &rotations, images, work).unwrap_err();
        assert_eq!(classified.code(), legacy.code());
        assert_eq!(classified.to_string(), legacy.to_string());
    }
    let mut collapsed = images;
    for lift in &mut collapsed {
        lift.shift = [0; 3];
    }
    // Resource and species checks take precedence even on a rejected branch.
    assert!(classify(&ctx, &source, &rotations, &collapsed, 19).is_err());
    assert!(classify(&ctx, &wrong_species, &rotations, &collapsed, 20).is_err());
    assert!(classify(&ctx, &source, &[], &[], 20).is_err());
}

struct CancelClassification(Ctx);
impl ProgressSink for CancelClassification {
    fn emit(&self, progress: &Progress) {
        if progress
            .stage
            .ends_with("symmetry/translation_frame/classify")
            && progress.fraction == Some(1.)
        {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_admissions_retention_and_completion_cancellation_cover_both_outcomes() {
    let n = 8192;
    let source = crystal(&vec![1; n]);
    let (rotations, images) = product_group([2, 1, 1], n / 2);
    let mut collapsed = images.clone();
    for lift in &mut collapsed {
        lift.shift = [0; 3];
    }
    let count = u64::try_from(n + rotations.len() + 1).unwrap();
    let retained = 128 * count + 4096;
    let peak = 256 * count + 4096 + retained;
    for (branch, rejected) in [(&images, false), (&collapsed, true)] {
        let ctx = Ctx::new().with_memory_limit(peak);
        let outcome = classify(&ctx, &source, &rotations, branch, u64::MAX).unwrap();
        assert_eq!(matches!(outcome, Candidate::Rejected(_)), rejected);
        assert_eq!(ctx.memory().used(), if rejected { 0 } else { retained });
        drop(outcome);
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(peak - 1);
        assert_eq!(
            classify(&ctx, &source, &rotations, branch, u64::MAX)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        for final_cancel in [false, true] {
            let ctx = Ctx::new().with_memory_limit(peak);
            let running = ctx
                .clone()
                .with_progress(Arc::new(CancelClassification(ctx.clone())));
            if !final_cancel {
                ctx.cancel_token().cancel();
            }
            assert_eq!(
                classify(&running, &source, &rotations, branch, u64::MAX)
                    .unwrap_err()
                    .code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}
