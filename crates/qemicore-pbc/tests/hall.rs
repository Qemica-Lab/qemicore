//! Full embedded-catalogue checks using independent integer operation algebra.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_pbc::{
    conventional::Centering,
    hall::{self, ExactOperation},
    origin,
    symmetry::Operation,
};
use std::{collections::BTreeSet, sync::Arc};

fn key(op: ExactOperation) -> [i32; 12] {
    let mut out = [0; 12];
    for (i, &value) in op.rotation.iter().flatten().enumerate() {
        out[i] = value;
    }
    out[9..].copy_from_slice(&op.translation_twelfths);
    out
}

fn product(a: [i32; 12], b: [i32; 12]) -> [i32; 12] {
    let mut out = [0; 12];
    for i in 0..3 {
        for j in 0..3 {
            out[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[j + 3] + a[3 * i + 2] * b[j + 6];
        }
        out[9 + i] = (a[3 * i] * b[9] + a[3 * i + 1] * b[10] + a[3 * i + 2] * b[11] + a[9 + i])
            .rem_euclid(12);
    }
    out
}

#[test]
fn all_settings_have_exact_closed_unique_groups_and_cover_all_international_numbers() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    assert_eq!(catalogue.entries().len(), 530);
    let mut numbers = BTreeSet::new();
    let mut operations = 0;
    let mut products = 0;
    for (index, entry) in catalogue.entries().iter().enumerate() {
        let metadata = entry.metadata();
        assert_eq!(usize::from(metadata.hall_index), index + 1);
        numbers.insert(metadata.international_number);
        let keys: BTreeSet<_> = entry.operations().iter().copied().map(key).collect();
        assert_eq!(keys.len(), entry.operations().len());
        assert!(keys.contains(&[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]));
        for &a in &keys {
            assert!(a[..9].iter().all(|v| (-1..=1).contains(v)));
            assert!(a[9..].iter().all(|v| (0..12).contains(v)));
            for &b in &keys {
                assert!(keys.contains(&product(a, b)));
                products += 1;
            }
        }
        operations += keys.len();
    }
    assert_eq!(numbers, (1..=230).collect());
    assert_eq!(operations, 7_388);
    assert_eq!(products, 398_298);
    assert_eq!(catalogue.products_checked(), products);
    assert!(catalogue.entry(0).is_err());
    assert!(catalogue.entry(531).is_err());
}

#[test]
fn reference_labels_distinguish_hall_indices_origin_choices_and_rhombohedral_settings() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    for (index, number, symbol, choice, count) in [
        (1, 1, "P 1", "", 1),
        (2, 2, "-P 1", "", 2),
        (433, 146, "R 3", "H", 9),
        (434, 146, "P 3*", "R", 3),
        (523, 225, "-F 4 2 3", "", 192),
        (525, 227, "F 4d 2 3 -1d", "1", 192),
        (526, 227, "-F 4vw 2vw 3", "2", 192),
        (530, 230, "-I 4bd 2c 3", "", 96),
    ] {
        let entry = catalogue.entry(index).unwrap();
        let metadata = entry.metadata();
        assert_eq!(metadata.international_number, number);
        assert_eq!(metadata.hall_symbol, symbol);
        assert_eq!(metadata.choice, choice);
        assert_eq!(entry.operations().len(), count);
    }
    assert!(
        catalogue
            .entries()
            .iter()
            .any(|e| e.metadata().hall_symbol.contains('"'))
    );
}

#[test]
fn b_centering_comes_from_exact_translations_not_the_upstream_enum() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    let mut count = 0;
    for entry in catalogue.entries() {
        let metadata = entry.metadata();
        if metadata.centering != Centering::B {
            continue;
        }
        count += 1;
        assert_eq!(metadata.source_centering, "PRIMITIVE");
        assert!(
            metadata
                .hall_symbol
                .trim_start_matches('-')
                .starts_with('B')
        );
        let translations: BTreeSet<_> = entry
            .operations()
            .iter()
            .filter(|o| o.rotation == Operation::IDENTITY.rotation)
            .map(|o| o.translation_twelfths)
            .collect();
        assert_eq!(translations, BTreeSet::from([[0; 3], [6, 0, 6]]));
    }
    assert_eq!(count, 40);
    for index in [13, 175, 302] {
        assert_eq!(
            catalogue.entry(index).unwrap().metadata().centering,
            Centering::B
        );
    }
}

#[test]
fn shifted_reference_groups_feed_the_native_origin_matcher() {
    let ctx = Ctx::new();
    let catalogue = hall::run(&ctx).unwrap();
    let shift = [0.137, 0.291, 0.419];
    for index in [1, 2, 6, 9, 81, 433, 434, 523, 525, 530] {
        let source: Vec<_> = catalogue
            .entry(index)
            .unwrap()
            .operations()
            .iter()
            .map(|o| o.fractional())
            .collect();
        let target: Vec<_> = source
            .iter()
            .map(|op| Operation {
                rotation: op.rotation,
                translation: std::array::from_fn(|i| {
                    (op.translation[i]
                        + (0..3)
                            .map(|j| f64::from(op.rotation[i][j]) * shift[j])
                            .sum::<f64>()
                        - shift[i])
                        .rem_euclid(1.)
                }),
            })
            .collect();
        let matched = origin::run(
            &ctx,
            &source,
            &target,
            origin::Settings {
                fractional_tolerance: 1e-10,
                max_candidates: 100_000,
                max_pair_tests: 100_000_000,
            },
        )
        .unwrap()
        .matched
        .expect("known shifted reference must match");
        assert!(matched.max_fractional_residual <= 1e-10);
    }
}

struct CancelAfterEntry(Ctx);
impl ProgressSink for CancelAfterEntry {
    fn emit(&self, progress: &Progress) {
        if progress.iteration == Some(17) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn small_storage_policy_and_mid_load_cancellation_are_explicit() {
    let ctx = Ctx::new().with_memory_limit(0);
    let catalogue = hall::run(&ctx).unwrap();
    assert_eq!(catalogue.entries().len(), 530);
    assert_eq!(ctx.memory().used(), 0, "below shared tracking threshold");
    drop(catalogue);
    let cancellation = ctx.child("test-cancel");
    let ctx = ctx.with_progress(Arc::new(CancelAfterEntry(cancellation)));
    assert_eq!(hall::run(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(hall::run(&ctx).unwrap_err().code(), "CANCELLED");
}

#[test]
fn catalogue_labels_and_exact_operations_are_thread_identical() {
    let mut expected = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            let ctx = Ctx::new();
            let catalogue = hall::run(&ctx).unwrap();
            format!("{:?}", catalogue.entries())
        });
        if let Some(expected) = &expected {
            assert_eq!(&actual, expected);
        } else {
            expected = Some(actual);
        }
    }
}
