use super::*;
use crate::{Lattice, Site, hall};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

fn settings() -> Settings {
    Settings {
        matching_tolerance: Length::bohr(0.01),
        validation_tolerance: Length::bohr(1e-9),
        max_principal_strain: 0.05,
        max_site_displacement: Length::bohr(0.01),
        max_site_tests: 100_000_000,
        max_permutation_products: 100_000_000,
    }
}

fn crystal(ctx: &Ctx, rows: [[f64; 3]; 3], positions: &[[f64; 3]]) -> Crystal {
    Crystal::new(
        ctx,
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        positions
            .iter()
            .map(|&fractional| Site { z: 14, fractional })
            .collect(),
    )
    .unwrap()
}

fn screw(ctx: &Ctx) -> Crystal {
    crystal(
        ctx,
        [
            [2.01, 0.0015, 0.01],
            [0.0002, 3.01, 0.0011],
            [0.02, 0.0013, 4.02],
        ],
        &[[0.13701, 0.233, 0.419], [0.863, 0.733, 0.58098]],
    )
}

#[test]
fn cubic_fit_has_analytic_metric_and_fixed_site_without_mutating_input() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let group = groups
        .entries()
        .iter()
        .find(|g| g.metadata().international_number == 221)
        .unwrap();
    let c = crystal(
        &ctx,
        [[2.02, 0., 0.], [0., 1.99, 0.], [0., 0., 2.01]],
        &[[2.00001, -3.00002, 4.00001]],
    );
    let hash = c.content_hash(&ctx).unwrap();
    let fitted = run(&ctx, &c, group, settings()).unwrap();
    let expected = ((2.02_f64.powi(2) + 1.99_f64.powi(2) + 2.01_f64.powi(2)) / 3.).sqrt();
    let rows = fitted.crystal().lattice().vectors_bohr();
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert!((value - if i == j { expected } else { 0. }).abs() < 1e-12);
        }
    }
    for (observed, expected) in fitted.crystal().sites()[0]
        .fractional
        .into_iter()
        .zip([2., -3., 4.])
    {
        assert!((observed - expected).abs() < 1e-12);
    }
    assert_eq!(c.content_hash(&ctx).unwrap(), hash);
    assert_eq!(fitted.hall_index(), group.metadata().hall_index);
    assert!(fitted.diagnostics().principal_strain > 0.001);
    assert!(fitted.diagnostics().input_residual.as_bohr() > 1e-5);
    assert!(fitted.diagnostics().output_residual.as_bohr() < 1e-12);
    assert!(fitted.diagnostics().metric_residual < 1e-12);
    assert!(fitted.crystal().lattice().is_right_handed());
}

#[test]
fn screw_projection_matches_the_two_site_analytic_average_and_exact_work_bounds() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let c = screw(&ctx);
    let exact = Settings {
        max_site_tests: 16,
        max_permutation_products: 16,
        ..settings()
    };
    let result = run(&ctx, &c, groups.entry(6).unwrap(), exact).unwrap();
    let expected = [[0.137_005, 0.233, 0.41901], [0.862_995, 0.733, 0.58099]];
    for (site, expected) in result.crystal().sites().iter().zip(expected) {
        for (actual, reference) in site.fractional.into_iter().zip(expected) {
            assert!((actual - reference).abs() < 1e-12);
        }
    }
    assert_eq!(result.diagnostics().site_tests, 16);
    assert_eq!(result.diagnostics().permutation_products, 16);
    for short in [
        Settings {
            max_site_tests: 15,
            ..exact
        },
        Settings {
            max_permutation_products: 15,
            ..exact
        },
    ] {
        assert_eq!(
            run(&ctx, &c, groups.entry(6).unwrap(), short)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert!(whole_bound(usize::MAX, usize::MAX, 2).is_err());
    assert_eq!(whole_bound(2, 2, 2).unwrap(), 16);
}

fn orbit(ctx: &Ctx, group: &Entry<'_>) -> Crystal {
    // Independent invariant Gram matrix and explicit 3x3 Cholesky fixture,
    // rather than calling the fitter to manufacture its own reference cell.
    let count = f64::from(u32::try_from(group.operations().len()).unwrap());
    let gram: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            f64::from(
                group
                    .operations()
                    .iter()
                    .map(|op| {
                        (0..3)
                            .map(|k| op.rotation[k][i] * op.rotation[k][j])
                            .sum::<i32>()
                    })
                    .sum::<i32>(),
            ) / count
        })
    });
    let mut rows = [[0.; 3]; 3];
    rows[0][0] = gram[0][0].sqrt();
    rows[1][0] = gram[1][0] / rows[0][0];
    rows[1][1] = (gram[1][1] - rows[1][0].powi(2)).sqrt();
    rows[2][0] = gram[2][0] / rows[0][0];
    rows[2][1] = (gram[2][1] - rows[2][0] * rows[1][0]) / rows[1][1];
    rows[2][2] = (gram[2][2] - rows[2][0].powi(2) - rows[2][1].powi(2)).sqrt();
    let rows = rows.map(|r| r.map(|x| 3. * x));
    let modulus = 12 * 997;
    let seed = [137 * 12, 233 * 12, 419 * 12];
    let sites: Vec<_> = group
        .operations()
        .iter()
        .map(|op| {
            std::array::from_fn(|i| {
                let numerator = (op.translation_twelfths[i] * 997
                    + (0..3).map(|j| op.rotation[i][j] * seed[j]).sum::<i32>())
                .rem_euclid(modulus);
                f64::from(numerator) / f64::from(modulus)
            })
        })
        .collect();
    crystal(ctx, rows, &sites)
}

#[test]
fn all_530_known_frames_fit_noisy_metrics_and_generic_sites() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    for group in groups.entries() {
        let exact = orbit(&ctx, group);
        for op in group.operations() {
            symmetry::validate_rotation(&exact, op.rotation).unwrap();
        }
        let mut rows = exact.lattice().vectors_bohr();
        rows[0][0] += 1e-5;
        rows[1][2] -= 2e-5;
        let mut positions: Vec<_> = exact.sites().iter().map(|s| s.fractional).collect();
        for (i, site) in positions.iter_mut().enumerate() {
            site[i % 3] += f64::from(u32::try_from(i % 7).unwrap()) * 1e-8;
        }
        let noisy = crystal(&ctx, rows, &positions);
        // Distinct rational sites have a Cartesian separation at least
        // (3/sqrt(192))/(12*997) > 1.8e-5 Bohr in this fixture. The chosen
        // perturbations give operation residuals below 3e-6 Bohr, so 1e-5
        // resolves the intended unique images before observing any test result.
        let fitted = run(
            &ctx,
            &noisy,
            group,
            Settings {
                matching_tolerance: Length::bohr(1e-5),
                ..settings()
            },
        )
        .unwrap_or_else(|e| panic!("Hall {}: {e}", group.metadata().hall_index));
        assert_eq!(fitted.crystal().sites().len(), exact.sites().len());
        assert!(fitted.diagnostics().output_residual.as_bohr() < 1e-9);
        assert!(fitted.diagnostics().max_site_displacement.as_bohr() < 1e-3);
        assert!(fitted.diagnostics().principal_strain < 1e-3);
        for op in group.operations() {
            symmetry::validate_rotation(fitted.crystal(), op.rotation).unwrap();
        }
    }
    // Same catalogue for fixtures and fitted group: consistency coverage, not
    // independent experimental validation or automatic noisy-frame discovery.
}

#[test]
fn invalid_inputs_excessive_changes_and_ambiguous_sites_are_refused() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let group = groups.entry(6).unwrap();
    let c = screw(&ctx);
    for bad in [
        Settings {
            matching_tolerance: Length::bohr(0.),
            ..settings()
        },
        Settings {
            matching_tolerance: Length::bohr(1.),
            ..settings()
        },
        Settings {
            validation_tolerance: Length::bohr(f64::NAN),
            ..settings()
        },
        Settings {
            validation_tolerance: Length::bohr(0.1),
            ..settings()
        },
        Settings {
            max_principal_strain: -0.1,
            ..settings()
        },
        Settings {
            max_principal_strain: f64::INFINITY,
            ..settings()
        },
        Settings {
            max_principal_strain: 0.26,
            ..settings()
        },
        Settings {
            max_principal_strain: 0.,
            ..settings()
        },
        Settings {
            max_site_displacement: Length::bohr(0.),
            ..settings()
        },
        Settings {
            max_site_displacement: Length::bohr(f64::NAN),
            ..settings()
        },
        Settings {
            max_site_displacement: Length::bohr(-0.1),
            ..settings()
        },
    ] {
        assert!(run(&ctx, &c, group, bad).is_err(), "{bad:?}");
    }
    let slab = Crystal::new(&ctx, *c.lattice(), [true, true, false], c.sites().to_vec()).unwrap();
    assert!(run(&ctx, &slab, group, settings()).is_err());
    let mut duplicated = c.sites().to_vec();
    duplicated.push(duplicated[0]);
    let ambiguous = Crystal::new(&ctx, *c.lattice(), [true; 3], duplicated).unwrap();
    assert!(run(&ctx, &ambiguous, group, settings()).is_err());
    let excessive = crystal(&ctx, [[3., 0., 0.], [0., 1., 0.], [0., 0., 1.]], &[[0.; 3]]);
    let cubic = groups
        .entries()
        .iter()
        .find(|g| g.metadata().international_number == 221)
        .unwrap();
    assert!(run(&ctx, &excessive, cubic, settings()).is_err());
}

#[test]
fn fitting_preserves_handedness_cartesian_orientation_order_images_and_thread_bits() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let group = groups.entry(6).unwrap();
    let c = screw(&ctx);
    let expected = run(&ctx, &c, group, settings()).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let fitted = pool.install(|| run(&ctx, &c, group, settings()).unwrap());
        assert_eq!(
            fitted.crystal().content_hash(&ctx).unwrap(),
            expected.crystal().content_hash(&ctx).unwrap()
        );
        assert_eq!(fitted.diagnostics(), expected.diagnostics());
    }
    // A fixed proper Cartesian rotation, then a Cartesian reflection. Neither
    // changes fractional operators; the latter must preserve left handedness.
    for reflect in [1., -1.] {
        let rotate = |r: [f64; 3]| {
            [
                reflect * (0.6 * r[0] - 0.8 * r[1]),
                0.8 * r[0] + 0.6 * r[1],
                r[2],
            ]
        };
        let mut positions: Vec<_> = c
            .sites()
            .iter()
            .map(|s| {
                [
                    s.fractional[0] + 2.,
                    s.fractional[1] - 3.,
                    s.fractional[2] + 4.,
                ]
            })
            .collect();
        positions.reverse();
        let transformed = crystal(&ctx, c.lattice().vectors_bohr().map(rotate), &positions);
        let fitted = run(&ctx, &transformed, group, settings()).unwrap();
        assert_eq!(
            fitted.crystal().lattice().is_right_handed(),
            transformed.lattice().is_right_handed()
        );
        for (a, b) in fitted
            .crystal()
            .lattice()
            .vectors_bohr()
            .into_iter()
            .zip(expected.crystal().lattice().vectors_bohr().map(rotate))
        {
            for (x, y) in a.into_iter().zip(b) {
                assert!((x - y).abs() < 1e-11);
            }
        }
        for (a, b) in fitted
            .crystal()
            .sites()
            .iter()
            .rev()
            .zip(expected.crystal().sites())
        {
            for axis in 0..3 {
                assert!(
                    (a.fractional[axis] - b.fractional[axis] - [2., -3., 4.][axis]).abs() < 1e-11
                );
            }
        }
    }
}

struct CancelFinal(Ctx);
impl ProgressSink for CancelFinal {
    fn emit(&self, event: &Progress) {
        if event.stage.ends_with("hall-fit") && event.iteration == Some(1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn final_cancellation_and_large_output_admission_return_no_partial_fit() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let c = screw(&ctx);
    let cancelled = ctx
        .child("final")
        .with_progress(Arc::new(CancelFinal(ctx.clone())));
    assert_eq!(
        run(&cancelled, &c, groups.entry(6).unwrap(), settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let owner = Ctx::new();
    let positions: Vec<_> = (0_u32..8192)
        .map(|i| [f64::from(i) / 8192., 0., 0.])
        .collect();
    let large = crystal(
        &owner,
        [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]],
        &positions,
    );
    let limited = Ctx::new().with_memory_limit(0);
    let err = run(
        &limited,
        &large,
        groups.entry(1).unwrap(),
        Settings {
            max_site_tests: u64::MAX,
            max_permutation_products: u64::MAX,
            ..settings()
        },
    )
    .unwrap_err();
    assert_eq!(err.code(), "MEM_EXCEEDED");
    assert_eq!(limited.memory().used(), 0);
}
