//! Catalogue matching checked against exact reference groups and native motifs.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Length,
};
use qemicore_pbc::{
    Crystal, Lattice, Site, conventional,
    hall::{self, matching},
    niggli, origin, primitive,
    spacegroup::SearchLimits,
    symmetry::Operation,
};
use std::{collections::BTreeSet, sync::Arc};

const SETTINGS: origin::Settings = origin::Settings {
    fractional_tolerance: 1e-10,
    max_candidates: 2_000_000,
    max_pair_tests: 2_000_000_000,
};

fn shifted(operations: &[hall::ExactOperation], shift: [f64; 3]) -> Vec<Operation> {
    operations
        .iter()
        .map(|o| {
            let op = o.fractional();
            Operation {
                rotation: op.rotation,
                translation: std::array::from_fn(|i| {
                    op.translation[i]
                        + (0..3)
                            .map(|j| f64::from(op.rotation[i][j]) * shift[j])
                            .sum::<f64>()
                        - shift[i]
                }),
            }
        })
        .collect()
}

fn check_bijection(source: &[Operation], reference: &[hall::ExactOperation], found: origin::Match) {
    let mut used = BTreeSet::new();
    for a in source {
        let translated: [f64; 3] = std::array::from_fn(|i| {
            a.translation[i]
                + (0..3)
                    .map(|j| f64::from(a.rotation[i][j]) * found.origin[j])
                    .sum::<f64>()
                - found.origin[i]
        });
        let candidates: Vec<_> = reference
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                a.rotation == b.rotation
                    && (0..3).all(|i| {
                        let d = translated[i] - f64::from(b.translation_twelfths[i]) / 12.;
                        (d - d.round()).abs() <= SETTINGS.fractional_tolerance
                    })
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(candidates.len(), 1);
        assert!(used.insert(candidates[0]));
    }
    assert_eq!(used.len(), reference.len());
}

#[test]
fn every_shifted_reference_is_recovered_without_changing_its_international_type() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    for entry in catalogue.entries() {
        let input = shifted(entry.operations(), [0.137, -0.291, 1.419]);
        let result = matching::run(&ctx, &catalogue, &input, SETTINGS)
            .unwrap_or_else(|e| panic!("Hall {}: {e:?}", entry.metadata().hall_index));
        assert!(
            result
                .entries()
                .iter()
                .any(|m| m.hall_index == entry.metadata().hall_index)
        );
        assert!(
            result
                .entries()
                .windows(2)
                .all(|w| w[0].hall_index < w[1].hall_index)
        );
        for found in result.entries() {
            let reference = catalogue.entry(found.hall_index).unwrap();
            assert_eq!(
                reference.metadata().international_number,
                entry.metadata().international_number
            );
            check_bijection(&input, reference.operations(), found.transformation);
        }
        assert!(result.origin_searches() >= result.entries().len());
        assert!(result.candidates() <= SETTINGS.max_candidates);
        assert!(result.pair_tests() <= SETTINGS.max_pair_tests);
    }
}

#[test]
fn origin_choices_are_retained_and_wrong_screw_handedness_is_not_selected() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    let input = shifted(
        catalogue.entry(525).unwrap().operations(),
        [0.13, 0.29, 0.41],
    );
    let result = matching::run(&ctx, &catalogue, &input, SETTINGS).unwrap();
    let indices: BTreeSet<_> = result.entries().iter().map(|m| m.hall_index).collect();
    assert!(indices.contains(&525) && indices.contains(&526));
    assert!(
        result.origin_searches() > result.entries().len(),
        "rotation-only matches must be tested and rejected"
    );
    // P 41 and P 43 have the same point group, but opposite invariant screws.
    let screw = catalogue
        .entries()
        .iter()
        .find(|e| e.metadata().international_number == 76)
        .unwrap();
    let input = shifted(screw.operations(), [0.13, 0.29, 0.41]);
    let result = matching::run(&ctx, &catalogue, &input, SETTINGS).unwrap();
    assert!(!result.entries().is_empty());
    assert!(result.entries().iter().all(|m| {
        catalogue
            .entry(m.hall_index)
            .unwrap()
            .metadata()
            .international_number
            == 76
    }));
}

#[test]
fn aggregate_limits_are_exact_and_never_return_partial_matches() {
    let ctx = Ctx::new().with_memory_limit(0);
    let catalogue = hall::run(&ctx).unwrap();
    let input = [Operation::IDENTITY];
    let result = matching::run(&ctx, &catalogue, &input, SETTINGS).unwrap();
    assert_eq!(result.entries().len(), 1);
    assert_eq!(result.entries()[0].hall_index, 1);
    assert_eq!(result.candidates(), 2, "validation plus one reference");
    assert_eq!(result.pair_tests(), 2);
    let exact = origin::Settings {
        max_candidates: result.candidates(),
        max_pair_tests: result.pair_tests(),
        ..SETTINGS
    };
    assert_eq!(
        matching::run(&ctx, &catalogue, &input, exact)
            .unwrap()
            .entries(),
        result.entries()
    );
    for settings in [
        origin::Settings {
            max_candidates: exact.max_candidates - 1,
            ..exact
        },
        origin::Settings {
            max_pair_tests: exact.max_pair_tests - 1,
            ..exact
        },
    ] {
        assert_eq!(
            matching::run(&ctx, &catalogue, &input, settings)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    // Multiple compatible cubic references consume a single shared allowance.
    let input = shifted(
        catalogue.entry(525).unwrap().operations(),
        [0.13, 0.29, 0.41],
    );
    let complete = matching::run(&ctx, &catalogue, &input, SETTINGS).unwrap();
    let exact = origin::Settings {
        max_candidates: complete.candidates(),
        max_pair_tests: complete.pair_tests(),
        ..SETTINGS
    };
    assert_eq!(
        matching::run(&ctx, &catalogue, &input, exact)
            .unwrap()
            .entries(),
        complete.entries()
    );
    for settings in [
        origin::Settings {
            max_candidates: exact.max_candidates - 1,
            ..exact
        },
        origin::Settings {
            max_pair_tests: exact.max_pair_tests - 1,
            ..exact
        },
    ] {
        assert_eq!(
            matching::run(&ctx, &catalogue, &input, settings)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert_eq!(
        ctx.memory().used(),
        0,
        "fixed storage below shared threshold"
    );
}

struct CancelAfter(Ctx);
impl ProgressSink for CancelAfter {
    fn emit(&self, p: &Progress) {
        if p.iteration == Some(530) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn invalid_inputs_empty_searches_and_cancellation_remain_distinct() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    for input in [
        vec![],
        vec![Operation::IDENTITY; 2],
        vec![Operation {
            rotation: [[0; 3]; 3],
            ..Operation::IDENTITY
        }],
        vec![Operation {
            translation: [f64::NAN; 3],
            ..Operation::IDENTITY
        }],
        vec![Operation::IDENTITY; 385],
    ] {
        assert_eq!(
            matching::run(&ctx, &catalogue, &input, SETTINGS)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for settings in [
        origin::Settings {
            fractional_tolerance: f64::NAN,
            ..SETTINGS
        },
        origin::Settings {
            max_candidates: 0,
            ..SETTINGS
        },
        origin::Settings {
            max_pair_tests: 0,
            ..SETTINGS
        },
    ] {
        assert_eq!(
            matching::run(&ctx, &catalogue, &[Operation::IDENTITY], settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut input = shifted(catalogue.entry(2).unwrap().operations(), [0.; 3]);
    input[0].translation[0] += 0.2; // Origin-invariant identity translation is wrong.
    assert!(
        matching::run(&ctx, &catalogue, &input, SETTINGS)
            .unwrap()
            .entries()
            .is_empty()
    );
    let cancel = ctx.child("cancel");
    let ctx = ctx
        .child("matching-cancel")
        .with_progress(Arc::new(CancelAfter(cancel)));
    assert_eq!(
        matching::run(&ctx, &catalogue, &[Operation::IDENTITY], SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        matching::run(&ctx, &catalogue, &[Operation::IDENTITY], SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn input_order_integer_images_and_threads_preserve_the_complete_search() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    // Dyadic shifts keep integer-image additions exact rather than testing input rounding.
    let input = shifted(
        catalogue.entry(523).unwrap().operations(),
        [0.125, 0.25, 0.375],
    );
    let expected = matching::run(&ctx, &catalogue, &input, SETTINGS).unwrap();
    let mut changed = input.clone();
    changed.reverse();
    for op in &mut changed {
        for (axis, t) in op.translation.iter_mut().enumerate() {
            *t += axis as f64 - 1.;
        }
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool
            .install(|| matching::run(&ctx, &catalogue, &changed, SETTINGS))
            .unwrap();
        assert_eq!(result.entries(), expected.entries());
        assert_eq!(result.candidates(), expected.candidates());
        assert_eq!(result.pair_tests(), expected.pair_tests());
        assert_eq!(result.origin_searches(), expected.origin_searches());
    }
}

#[test]
fn independently_detected_conventional_fcc_and_diamond_match_reference_groups() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    for (diamond, number) in [(false, 225), (true, 227)] {
        let mut sites = Vec::new();
        for offset in if diamond { &[0., 0.25][..] } else { &[0.][..] } {
            for t in [[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]] {
                sites.push(Site {
                    z: 14,
                    fractional: std::array::from_fn(|i| t[i] + offset + [0.13, 0.29, 0.41][i]),
                });
            }
        }
        let crystal = Crystal::new(
            &ctx,
            Lattice::new([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]].map(|r| r.map(Length::bohr)))
                .unwrap(),
            [true; 3],
            sites,
        )
        .unwrap();
        let primitive =
            primitive::run(&ctx, &crystal, Length::bohr(1e-7), SearchLimits::default()).unwrap();
        let conventional = conventional::crystal::run(
            &ctx,
            &primitive,
            conventional::crystal::Settings {
                basis: conventional::Settings {
                    niggli: niggli::Settings {
                        relative_tolerance: 1e-10,
                        max_steps: 10_000,
                    },
                    max_plane_steps: 10_000,
                },
                site_tolerance: Length::bohr(1e-9),
                max_matching_steps: 1_000_000_000,
            },
        )
        .unwrap();
        let matches = matching::run(&ctx, &catalogue, conventional.operations(), SETTINGS).unwrap();
        assert!(!matches.entries().is_empty());
        for found in matches.entries() {
            let reference = catalogue.entry(found.hall_index).unwrap();
            assert_eq!(reference.metadata().international_number, number);
            check_bijection(
                conventional.operations(),
                reference.operations(),
                found.transformation,
            );
        }
    }
}
