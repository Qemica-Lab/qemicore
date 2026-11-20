//! Independent exact rational orbit checks for every embedded Wyckoff position.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_pbc::{hall, wyckoff};
use std::{collections::BTreeSet, sync::Arc};

const DENOMINATOR: i64 = 24 * 32_749;

fn representative(p: &wyckoff::Position<'_>) -> [i64; 3] {
    std::array::from_fn(|i| {
        (24 * (i64::from(p.coefficients[i][0])
            + 29 * i64::from(p.coefficients[i][1])
            + 841 * i64::from(p.coefficients[i][2]))
            + 32_749 * i64::from(p.translation_twenty_fourths[i]))
        .rem_euclid(DENOMINATOR)
    })
}

#[test]
fn every_reference_has_the_expected_exact_rational_orbit_and_stabilizer() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    assert_eq!(catalogue.positions().len(), 3_467);
    let mut ranks = [0; 4];
    let mut products = 0;
    for index in 1..=530 {
        let positions = catalogue.setting(index).unwrap();
        assert_eq!(positions.last().unwrap().letter, 'a');
        assert_eq!(positions.first().unwrap().rank, 3);
        let ops = groups.entry(index).unwrap().operations();
        for p in positions {
            assert_eq!(p.hall_index, index);
            ranks[usize::from(p.rank)] += 1;
            let f = representative(p);
            let mut orbit = BTreeSet::new();
            let mut stabilizer = 0;
            for op in ops {
                let point: [i64; 3] = std::array::from_fn(|i| {
                    (i64::from(op.rotation[i][0]) * f[0]
                        + i64::from(op.rotation[i][1]) * f[1]
                        + i64::from(op.rotation[i][2]) * f[2]
                        + i64::from(op.translation_twelfths[i]) * (DENOMINATOR / 12))
                        .rem_euclid(DENOMINATOR)
                });
                stabilizer += usize::from(point == f);
                orbit.insert(point);
                products += 1;
            }
            assert_eq!(
                orbit.len(),
                usize::from(p.multiplicity),
                "{index} {}",
                p.letter
            );
            assert_eq!(orbit.len() * stabilizer, ops.len());
        }
    }
    assert_eq!(ranks, [1259, 1304, 374, 530]);
    assert_eq!(products, 60_675);
    assert_eq!(catalogue.products_checked(), products);
    assert!(catalogue.setting(0).is_err());
    assert!(catalogue.setting(531).is_err());
}

#[test]
fn inversion_and_fcc_labels_preserve_setting_and_letter_conventions() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let c = wyckoff::run(&ctx, &groups).unwrap();
    let inversion = c.setting(2).unwrap();
    assert_eq!(inversion.len(), 9);
    assert_eq!(
        (
            inversion[0].letter,
            inversion[0].multiplicity,
            inversion[0].rank
        ),
        ('i', 2, 3)
    );
    let origin = inversion.last().unwrap();
    assert_eq!(origin.site_symmetry, "-1");
    assert_eq!(origin.coefficients, [[0; 3]; 3]);
    assert_eq!(origin.translation_twenty_fourths, [0; 3]);
    let fcc_origin = c.setting(523).unwrap().last().unwrap();
    assert_eq!((fcc_origin.letter, fcc_origin.multiplicity), ('a', 4));
    assert_eq!(fcc_origin.site_symmetry, "m-3m");
    let upper: Vec<_> = c.positions().iter().filter(|p| p.letter == 'A').collect();
    assert!(!upper.is_empty());
    for p in upper {
        assert_eq!(c.setting(p.hall_index).unwrap().len(), 27);
        assert_eq!(p.rank, 3);
    }
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("wyckoff-reference") && p.iteration == Some(3_467) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn final_event_cancellation_and_small_allocation_policy_are_preserved() {
    let ctx = Ctx::new().with_memory_limit(0);
    let groups = hall::run(&ctx).unwrap();
    let loaded = wyckoff::run(&ctx, &groups).unwrap();
    assert_eq!(loaded.positions().len(), 3_467);
    assert_eq!(ctx.memory().used(), 0);
    drop(loaded);
    let child = ctx
        .child("cancel-test")
        .with_progress(Arc::new(CancelFinal(ctx.child("cancel"))));
    assert_eq!(
        wyckoff::run(&child, &groups).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(wyckoff::run(&ctx, &groups).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn lookup_is_identical_across_thread_counts_without_external_resources() {
    let mut baseline = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let groups = hall::run(&ctx).unwrap();
                let c = wyckoff::run(&ctx, &groups).unwrap();
                c.positions().to_vec()
            });
        if let Some(expected) = &baseline {
            assert_eq!(&actual, expected);
        } else {
            baseline = Some(actual);
        }
    }
}
