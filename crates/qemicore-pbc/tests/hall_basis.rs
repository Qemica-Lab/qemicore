//! Proper reference-axis transport, shared ceilings, cancellation and chirality.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Length,
};
use qemicore_pbc::{
    Crystal, Lattice, Site, conventional, hall, niggli, origin, primitive,
    spacegroup::SearchLimits, symmetry::Operation, wyckoff,
};
use std::{collections::BTreeSet, sync::Arc};

fn settings() -> hall::crystal::Settings {
    hall::crystal::Settings {
        preferred_hall_index: None,
        origin: origin::Settings {
            fractional_tolerance: 1e-10,
            max_candidates: 2_000_000,
            max_pair_tests: 2_000_000_000,
        },
        points: wyckoff::site::Settings {
            fractional_tolerance: 1e-10,
            max_pair_tests: 100_000_000,
            max_projector_tests: 1_000_000,
        },
        cartesian_tolerance: Length::bohr(1e-9),
        max_validation_steps: 100_000_000_000,
        max_site_tests: 100_000_000,
        max_permutation_products: 100_000_000,
    }
}

fn motif(ctx: &Ctx, entry: &hall::Entry<'_>, changed: bool) -> Crystal {
    let mut sites = Vec::new();
    for (z, seed) in [(1, [137 * 12, 271 * 12, 419 * 12]), (8, [0; 3])] {
        let orbit: BTreeSet<[i32; 3]> = entry
            .operations()
            .iter()
            .map(|op| {
                std::array::from_fn(|i| {
                    ((0..3).map(|j| op.rotation[i][j] * seed[j]).sum::<i32>()
                        + 1009 * op.translation_twelfths[i])
                        .rem_euclid(12 * 1009)
                })
            })
            .collect();
        sites.extend(orbit.into_iter().map(|p| {
            let f = p.map(|v| f64::from(v) / (12. * 1009.));
            Site {
                z,
                fractional: if changed {
                    [f[0] + 2., f[1] - f[0] - 1., -f[2] + 3.]
                } else {
                    f
                },
            }
        }));
    }
    let rows = if changed {
        sites.reverse();
        [[3., 3., 0.], [0., 3., 0.], [0., 0., -3.]]
    } else {
        [[3., 0., 0.], [0., 3., 0.], [0., 0., 3.]]
    };
    Crystal::new(
        ctx,
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn convert<'ctx>(ctx: &'ctx Ctx, c: &Crystal) -> conventional::crystal::Conversion<'ctx> {
    let p = primitive::run(ctx, c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    conventional::crystal::run(
        ctx,
        &p,
        conventional::crystal::Settings {
            basis: conventional::Settings {
                niggli: niggli::Settings {
                    relative_tolerance: 1e-10,
                    max_steps: 10_000,
                },
                max_plane_steps: 10_000,
            },
            site_tolerance: Length::bohr(1e-9),
            max_matching_steps: 100_000_000_000,
        },
    )
    .unwrap()
}

fn check_geometry(c: &conventional::crystal::Conversion<'_>, r: &hall::crystal::Assignment<'_>) {
    let p = r.reference_transform();
    let origin = r.selected().transformation.origin;
    let rows = c.crystal().lattice().vectors_bohr();
    let target = r.crystal().lattice().vectors_bohr();
    assert!(r.crystal().lattice().is_right_handed());
    assert_eq!(r.basis().transform, c.basis().transform);
    for (i, row) in p.iter().enumerate() {
        let (axis, &sign) = row.iter().enumerate().find(|(_, x)| **x != 0).unwrap();
        assert_eq!(
            target[i].map(f64::to_bits),
            rows[axis].map(|v| (f64::from(sign) * v).to_bits())
        );
        for (a, b) in c.crystal().sites().iter().zip(r.crystal().sites()) {
            assert_eq!(a.z, b.z);
            assert_eq!(
                b.fractional[i].to_bits(),
                (f64::from(sign) * a.fractional[axis] - origin[i]).to_bits()
            );
        }
    }
    for (i, (a, b)) in c
        .crystal()
        .sites()
        .iter()
        .zip(r.crystal().sites())
        .enumerate()
    {
        let old = c.crystal().lattice().cartesian(a.fractional).unwrap();
        let mapped = r
            .crystal()
            .lattice()
            .cartesian(std::array::from_fn(|j| b.fractional[j] + origin[j]))
            .unwrap();
        assert!(
            (old.x - mapped.x)
                .hypot(old.y - mapped.y)
                .hypot(old.z - mapped.z)
                < 1e-12
        );
        let label = r.sites()[i];
        assert_eq!(
            Some((label.primitive_source, label.centering_coset)),
            c.source(i)
        );
    }
}

#[test]
fn axis_fallback_reports_frame_and_globally_shared_origin_work() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let points = wyckoff::run(&ctx, &groups).unwrap();
    let c = convert(&ctx, &motif(&ctx, groups.entry(501).unwrap(), false));
    let before = c.crystal().to_json(&ctx).unwrap();
    let r = hall::crystal::run(&ctx, &c, &groups, &points, settings()).unwrap();
    assert_eq!(r.international_number(), 205);
    assert_ne!(r.reference_transform(), Operation::IDENTITY.rotation);
    let d = r.diagnostics();
    assert!((2..=hall::crystal::MAX_BASIS_TRIALS).contains(&d.basis_trials));
    assert!(d.origin_candidates > r.matches().candidates());
    assert!(d.origin_pair_tests > r.matches().pair_tests());
    assert!(d.origin_searches > r.matches().origin_searches());
    check_geometry(&c, &r);
    let mut exact = settings();
    exact.origin.max_candidates = d.origin_candidates;
    exact.origin.max_pair_tests = d.origin_pair_tests;
    let same = hall::crystal::run(&ctx, &c, &groups, &points, exact).unwrap();
    assert_eq!(same.diagnostics(), d);
    assert_eq!(same.reference_transform(), r.reference_transform());
    assert_eq!(same.sites(), r.sites());
    for which in 0..2 {
        let mut short = exact;
        if which == 0 {
            short.origin.max_candidates -= 1;
        } else {
            short.origin.max_pair_tests -= 1;
        }
        assert_eq!(
            hall::crystal::run(&ctx, &c, &groups, &points, short)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert_eq!(c.crystal().to_json(&ctx).unwrap(), before);
}

#[test]
fn explicitly_requested_axis_settings_keep_the_original_conventional_basis() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let points = wyckoff::run(&ctx, &groups).unwrap();
    let c = convert(&ctx, &motif(&ctx, groups.entry(3).unwrap(), false));
    let baseline = hall::crystal::run(&ctx, &c, &groups, &points, settings()).unwrap();
    assert_eq!(baseline.reference_transform(), Operation::IDENTITY.rotation);
    assert_eq!(baseline.diagnostics().basis_trials, 1);
    for index in [4, 5] {
        let requested = hall::crystal::Settings {
            preferred_hall_index: Some(index),
            ..settings()
        };
        let r = hall::crystal::run(&ctx, &c, &groups, &points, requested).unwrap();
        assert_eq!(r.selected().hall_index, index);
        assert_eq!(r.international_number(), 3);
        assert!(r.diagnostics().basis_trials > 1);
        check_geometry(&c, &r);
    }
}

struct CancelBasis {
    token: Ctx,
    trial: u64,
}
impl ProgressSink for CancelBasis {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("hall-basis") && p.iteration == Some(self.trial) {
            self.token.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_after_first_or_final_basis_attempt_returns_no_assignment() {
    let root = Ctx::new();
    let groups = hall::run(&root).unwrap();
    let points = wyckoff::run(&root, &groups).unwrap();
    let c = convert(&root, &motif(&root, groups.entry(501).unwrap(), false));
    let reference = hall::crystal::run(&root, &c, &groups, &points, settings()).unwrap();
    for trial in [1, reference.diagnostics().basis_trials as u64] {
        let token = Ctx::new();
        let ctx = token.child("run").with_progress(Arc::new(CancelBasis {
            token: token.child("token"),
            trial,
        }));
        assert_eq!(
            hall::crystal::run(&ctx, &c, &groups, &points, settings())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn axis_search_preserves_chiral_types_and_thread_identity_under_basis_changes() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let points = wyckoff::run(&ctx, &groups).unwrap();
    for (index, number) in [(492, 198), (493, 199), (501, 205), (508, 212), (509, 213)] {
        for changed in [false, true] {
            let c = convert(&ctx, &motif(&ctx, groups.entry(index).unwrap(), changed));
            let mut previous = None;
            for threads in [1, 2, 8] {
                let value = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let r = hall::crystal::run(&ctx, &c, &groups, &points, settings()).unwrap();
                        assert_eq!(r.international_number(), number);
                        check_geometry(&c, &r);
                        (
                            r.crystal().to_json(&ctx).unwrap(),
                            r.selected(),
                            r.reference_transform(),
                            r.diagnostics(),
                            r.sites().to_vec(),
                        )
                    });
                if let Some(old) = previous.replace(value.clone()) {
                    assert_eq!(old, value);
                }
            }
        }
    }
}
