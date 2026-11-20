//! Native classification checked against independently evaluated exact orbits.
use qemicore_common::ctx::{Ctx, Progress, ProgressSink};
use qemicore_pbc::{
    hall,
    wyckoff::{self, site},
};
use std::{collections::BTreeSet, sync::Arc};

const SETTINGS: site::Settings = site::Settings {
    fractional_tolerance: 1e-10,
    max_pair_tests: 20_000,
    max_projector_tests: 6_000,
};

#[path = "wyckoff_site/parameters.rs"]
mod parameters;

fn generic(p: &wyckoff::Position<'_>) -> [f64; 3] {
    std::array::from_fn(|i| {
        f64::from(p.coefficients[i][0] + 29 * p.coefficients[i][1] + 841 * p.coefficients[i][2])
            / 32_749.
            + f64::from(p.translation_twenty_fourths[i]) / 24.
    })
}

#[test]
fn every_generic_reference_recovers_its_own_label_and_projector() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let positions = wyckoff::run(&ctx, &groups).unwrap();
    for p in positions.positions() {
        let result = site::run(
            &ctx,
            &groups,
            &positions,
            p.hall_index,
            generic(p),
            SETTINGS,
        )
        .unwrap();
        assert_eq!(
            (result.letter, result.multiplicity, result.rank),
            (p.letter, p.multiplicity, p.rank),
            "{} {}",
            p.hall_index,
            p.letter
        );
        assert_eq!(result.site_symmetry, p.site_symmetry);
        assert_eq!(
            usize::from(result.stabilizer_order * result.multiplicity),
            groups.entry(p.hall_index).unwrap().operations().len()
        );
        assert!(
            result
                .representative
                .iter()
                .all(|&v| (0.0..1.0).contains(&v))
        );
        assert!(result.max_orbit_residual <= SETTINGS.fractional_tolerance);
        assert!(result.max_projector_residual <= SETTINGS.fractional_tolerance);
        let mapped: [f64; 3] = std::array::from_fn(|i| {
            (0..3)
                .map(|j| f64::from(p.coefficients[i][j]) * result.representative[j])
                .sum::<f64>()
                + f64::from(p.translation_twenty_fourths[i]) / 24.
        });
        for (a, b) in mapped.into_iter().zip(result.representative) {
            let d = a - b;
            assert!((d - d.round()).abs() <= SETTINGS.fractional_tolerance);
        }
    }
}

fn exact_letter(
    group: &hall::Entry<'_>,
    positions: &[wyckoff::Position<'_>],
    f: [i32; 3],
) -> (char, usize) {
    let orbit: BTreeSet<[i32; 3]> = group
        .operations()
        .iter()
        .map(|op| {
            std::array::from_fn(|i| {
                (op.rotation[i][0] * f[0]
                    + op.rotation[i][1] * f[1]
                    + op.rotation[i][2] * f[2]
                    + 2 * op.translation_twelfths[i])
                    .rem_euclid(24)
            })
        })
        .collect();
    let matches: Vec<_> = positions
        .iter()
        .filter(|p| usize::from(p.multiplicity) == orbit.len())
        .filter(|p| {
            orbit.iter().any(|f| {
                (0..3).all(|i| {
                    (p.coefficients[i][0] * f[0]
                        + p.coefficients[i][1] * f[1]
                        + p.coefficients[i][2] * f[2]
                        + p.translation_twenty_fourths[i]
                        - f[i])
                        .rem_euclid(24)
                        == 0
                })
            })
        })
        .collect();
    assert_eq!(matches.len(), 1);
    (matches[0].letter, orbit.len())
}

#[test]
fn special_parameter_values_are_reclassified_by_actual_exact_orbits() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let parameters = [
        [0, 0, 0],
        [12, 12, 12],
        [8, 8, 8],
        [6, 6, 6],
        [12, 0, 0],
        [0, 12, 0],
        [0, 0, 12],
        [4, 8, 12],
        [6, 12, 18],
        [3, 9, 15],
    ];
    let mut seen = BTreeSet::new();
    let mut specialized = 0;
    for p in catalogue.positions() {
        for u in parameters {
            let f: [i32; 3] = std::array::from_fn(|i| {
                (p.coefficients[i][0] * u[0]
                    + p.coefficients[i][1] * u[1]
                    + p.coefficients[i][2] * u[2]
                    + p.translation_twenty_fourths[i])
                    .rem_euclid(24)
            });
            if !seen.insert((p.hall_index, f)) {
                continue;
            }
            let (letter, multiplicity) = exact_letter(
                groups.entry(p.hall_index).unwrap(),
                catalogue.setting(p.hall_index).unwrap(),
                f,
            );
            let actual = site::run(
                &ctx,
                &groups,
                &catalogue,
                p.hall_index,
                f.map(|v| f64::from(v) / 24.),
                SETTINGS,
            )
            .unwrap();
            assert_eq!(
                (actual.letter, usize::from(actual.multiplicity)),
                (letter, multiplicity),
                "{} {f:?}",
                p.hall_index
            );
            specialized += usize::from(multiplicity < usize::from(p.multiplicity));
        }
    }
    assert_eq!(seen.len(), 13_221);
    assert_eq!(specialized, 4_263);
}

#[test]
fn exact_work_limits_apply_to_complete_searches_without_partial_labels() {
    let ctx = Ctx::new().with_memory_limit(0);
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let f = [0.137, 0.291, 0.419];
    let result = site::run(&ctx, &groups, &catalogue, 9, f, SETTINGS).unwrap();
    assert_eq!((result.pair_tests, result.projector_tests), (6, 4));
    let exact = site::Settings {
        max_pair_tests: 6,
        max_projector_tests: 4,
        ..SETTINGS
    };
    assert_eq!(
        site::run(&ctx, &groups, &catalogue, 9, f, exact).unwrap(),
        result
    );
    for settings in [
        site::Settings {
            max_pair_tests: 5,
            ..exact
        },
        site::Settings {
            max_projector_tests: 3,
            ..exact
        },
    ] {
        assert_eq!(
            site::run(&ctx, &groups, &catalogue, 9, f, settings)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_domains_and_unresolved_tolerances_are_refused() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    for index in [0, 531] {
        assert!(site::run(&ctx, &groups, &catalogue, index, [0.; 3], SETTINGS).is_err());
    }
    for v in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        4_503_599_627_370_496.,
        -4_503_599_627_370_496.,
    ] {
        assert!(site::run(&ctx, &groups, &catalogue, 1, [v, 0., 0.], SETTINGS).is_err());
    }
    for settings in [
        site::Settings {
            fractional_tolerance: f64::NAN,
            ..SETTINGS
        },
        site::Settings {
            fractional_tolerance: 0.,
            ..SETTINGS
        },
        site::Settings {
            fractional_tolerance: 1e-7 * 11.,
            ..SETTINGS
        },
        site::Settings {
            max_pair_tests: 0,
            ..SETTINGS
        },
        site::Settings {
            max_projector_tests: 0,
            ..SETTINGS
        },
    ] {
        assert!(site::run(&ctx, &groups, &catalogue, 1, [0.; 3], settings).is_err());
    }
    let tol = SETTINGS.fractional_tolerance;
    assert_eq!(
        site::run(&ctx, &groups, &catalogue, 2, [0.75 * tol, 0., 0.], SETTINGS)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let special = site::run(&ctx, &groups, &catalogue, 2, [0.; 3], SETTINGS).unwrap();
    assert_eq!((special.letter, special.multiplicity), ('a', 1));
    let general = site::run(&ctx, &groups, &catalogue, 2, [1.5 * tol, 0., 0.], SETTINGS).unwrap();
    assert_eq!((general.letter, general.multiplicity), ('i', 2));
    let p1 = site::run(&ctx, &groups, &catalogue, 1, [0.; 3], SETTINGS).unwrap();
    assert_ne!(
        p1.site_symmetry, special.site_symmetry,
        "a point cannot select its own Hall setting"
    );
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("wyckoff-site") && p.iteration == Some(2) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn final_progress_cancellation_never_returns_an_assignment() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let catalogue = wyckoff::run(&ctx, &groups).unwrap();
    let child = ctx
        .child("site-cancel")
        .with_progress(Arc::new(CancelFinal(ctx.child("cancel"))));
    assert_eq!(
        site::run(&child, &groups, &catalogue, 1, [0.; 3], SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        site::run(&ctx, &groups, &catalogue, 1, [0.; 3], SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn symmetry_images_integer_images_and_threads_preserve_assignments() {
    let mut baseline = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let groups = hall::run(&ctx).unwrap();
                let catalogue = wyckoff::run(&ctx, &groups).unwrap();
                let f = [0.125, 0.25, 0.375];
                let expected = site::run(&ctx, &groups, &catalogue, 523, f, SETTINGS).unwrap();
                for op in groups.entry(523).unwrap().operations() {
                    let image = std::array::from_fn(|i| {
                        (0..3)
                            .map(|j| f64::from(op.rotation[i][j]) * f[j])
                            .sum::<f64>()
                            + f64::from(op.translation_twelfths[i]) / 12.
                            + 2.
                    });
                    assert_eq!(
                        site::run(&ctx, &groups, &catalogue, 523, image, SETTINGS).unwrap(),
                        expected
                    );
                }
                expected
            });
        if let Some(expected) = baseline {
            assert_eq!(actual, expected);
        } else {
            baseline = Some(actual);
        }
    }
}
