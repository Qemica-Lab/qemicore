//! Independent native physical motifs, explicit settings and aggregate work gates.
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Length,
};
use qemicore_pbc::{
    Crystal, Lattice, Site, conventional,
    hall::{self, crystal},
    niggli, origin, primitive,
    spacegroup::SearchLimits,
    wyckoff,
};
use std::{collections::BTreeSet, sync::Arc};

fn settings() -> crystal::Settings {
    crystal::Settings {
        preferred_hall_index: None,
        origin: origin::Settings {
            fractional_tolerance: 1e-10,
            max_candidates: 2_000_000,
            max_pair_tests: 2_000_000_000,
        },
        points: wyckoff::site::Settings {
            fractional_tolerance: 1e-10,
            max_pair_tests: 1_000_000,
            max_projector_tests: 100_000,
        },
        cartesian_tolerance: Length::bohr(1e-9),
        max_validation_steps: 1_000_000_000,
        max_site_tests: 1_000_000,
        max_permutation_products: 10_000_000,
    }
}

fn motif(ctx: &Ctx, name: &str, changed: bool) -> Crystal {
    let centers = [[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];
    let mut sites = Vec::new();
    match name {
        "fcc" | "diamond" | "rocksalt" => {
            for t in centers {
                sites.push(Site {
                    z: if name == "rocksalt" { 11 } else { 14 },
                    fractional: t,
                });
                if name != "fcc" {
                    sites.push(Site {
                        z: if name == "rocksalt" { 17 } else { 14 },
                        fractional: t.map(|v| v + if name == "rocksalt" { 0.5 } else { 0.25 }),
                    });
                }
            }
        }
        "bcc" | "cscl" => {
            sites.push(Site {
                z: 11,
                fractional: [0.; 3],
            });
            sites.push(Site {
                z: if name == "cscl" { 17 } else { 11 },
                fractional: [0.5; 3],
            });
        }
        "triclinic" | "monoclinic" | "orthorhombic" | "tetragonal" | "hexagonal"
        | "rhombohedral" => {
            sites.push(Site {
                z: 14,
                fractional: [0.; 3],
            });
        }
        "p1" => {
            for (z, fractional) in [
                (1, [0.137, 0.23, 0.419]),
                (8, [0.271, 0.377, 0.511]),
                (14, [0.431, 0.563, 0.697]),
            ] {
                sites.push(Site { z, fractional });
            }
        }
        _ => panic!("unknown motif"),
    }
    for site in &mut sites {
        for (f, shift) in site.fractional.iter_mut().zip([0.137, -0.291, 0.419]) {
            *f += shift;
        }
        if changed {
            let f = site.fractional;
            site.fractional = [f[0] + 2., f[1] - f[0] - 1., -f[2] + 3.];
        }
    }
    if changed {
        sites.reverse();
    }
    let mut rows = lattice_rows(name);
    if changed {
        rows = [
            std::array::from_fn(|i| rows[0][i] + rows[1][i]),
            rows[1],
            rows[2].map(|v| -v),
        ];
    }
    Crystal::new(
        ctx,
        Lattice::new(rows.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn lattice_rows(name: &str) -> [[f64; 3]; 3] {
    match name {
        "p1" | "triclinic" => [[3., 0., 0.], [0.7, 4., 0.], [0.2, 0.9, 5.]],
        "monoclinic" => [[4., 0., 0.], [0., 5., 0.], [1., 0., 6.]],
        "orthorhombic" => [[3., 0., 0.], [0., 4., 0.], [0., 0., 5.]],
        "tetragonal" => [[4., 0., 0.], [0., 4., 0.], [0., 0., 6.]],
        "hexagonal" => [[4., 0., 0.], [-2., 2. * 3_f64.sqrt(), 0.], [0., 0., 6.]],
        "rhombohedral" => [
            [4., 0., 0.],
            [1., 15_f64.sqrt(), 0.],
            [1., 3. / 15_f64.sqrt(), 14.4_f64.sqrt()],
        ],
        _ => [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
    }
}

fn convert<'a>(ctx: &'a Ctx, c: &Crystal) -> conventional::crystal::Conversion<'a> {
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
            max_matching_steps: 1_000_000_000,
        },
    )
    .unwrap()
}

fn check_physical(result: &crystal::Assignment<'_>, groups: &hall::Catalogue<'_>) {
    let c = result.crystal();
    let n = c.sites().len();
    let ops = groups
        .entry(result.selected().hall_index)
        .unwrap()
        .operations();
    for op in ops {
        let mut used = BTreeSet::new();
        for (i, site) in c.sites().iter().enumerate() {
            let image: [f64; 3] = std::array::from_fn(|a| {
                (0..3)
                    .map(|b| f64::from(op.rotation[a][b]) * site.fractional[b])
                    .sum::<f64>()
                    + f64::from(op.translation_twelfths[a]) / 12.
            });
            let found: Vec<_> = c
                .sites()
                .iter()
                .enumerate()
                .filter(|(_, other)| other.z == site.z)
                .filter(|(_, other)| {
                    let d = std::array::from_fn(|a| {
                        let v = image[a] - other.fractional[a];
                        v - v.round()
                    });
                    let p = c.lattice().cartesian(d).unwrap();
                    p.x.hypot(p.y).hypot(p.z) <= 1e-9
                })
                .map(|(j, _)| j)
                .collect();
            assert_eq!(found.len(), 1);
            assert!(used.insert(found[0]));
            assert_eq!(
                result.sites()[i].equivalent_site,
                result.sites()[found[0]].equivalent_site
            );
        }
        assert_eq!(used.len(), n);
    }
}

#[test]
fn physical_motifs_receive_consistent_types_labels_orbits_and_lineage() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
    for (name, number, atoms, orbit_count, orbit_size) in [
        ("fcc", 225, 4, 1, 4),
        ("diamond", 227, 8, 1, 8),
        ("rocksalt", 225, 8, 2, 4),
        ("bcc", 229, 2, 1, 2),
        ("cscl", 221, 2, 2, 1),
        ("triclinic", 2, 1, 1, 1),
        ("monoclinic", 10, 1, 1, 1),
        ("orthorhombic", 47, 1, 1, 1),
        ("tetragonal", 123, 1, 1, 1),
        ("hexagonal", 191, 1, 1, 1),
        ("rhombohedral", 166, 3, 1, 3),
        ("p1", 1, 3, 3, 1),
    ] {
        let c = motif(&ctx, name, false);
        let conv = convert(&ctx, &c);
        let before = conv.crystal().to_json(&ctx).unwrap();
        let r = crystal::run(&ctx, &conv, &groups, &wyckoff, settings()).unwrap();
        assert_eq!(r.international_number(), number, "{name}");
        assert_eq!(r.sites().len(), atoms);
        assert_eq!(r.crystal().lattice(), conv.crystal().lattice());
        assert_eq!(r.basis().transform, conv.basis().transform);
        let orbits: BTreeSet<_> = r.sites().iter().map(|s| s.equivalent_site).collect();
        assert_eq!(orbits.len(), orbit_count);
        for (i, label) in r.sites().iter().enumerate() {
            assert_eq!(usize::from(label.point.multiplicity), orbit_size);
            assert_eq!(label.point.rank, if name == "p1" { 3 } else { 0 });
            assert_eq!(label.point.hall_index, r.selected().hall_index);
            assert_eq!(
                Some((label.primitive_source, label.centering_coset)),
                conv.source(i)
            );
            assert_eq!(r.crystal().sites()[i].z, conv.crystal().sites()[i].z);
            for a in 0..3 {
                assert_eq!(
                    r.crystal().sites()[i].fractional[a].to_bits(),
                    (conv.crystal().sites()[i].fractional[a]
                        - r.selected().transformation.origin[a])
                        .to_bits()
                );
            }
        }
        check_physical(&r, &groups);
        assert_eq!(conv.crystal().to_json(&ctx).unwrap(), before);
    }
}

#[test]
fn explicit_origin_choices_are_retained_and_unavailable_settings_refused() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
    let conv = convert(&ctx, &motif(&ctx, "diamond", false));
    for index in [525, 526] {
        let s = crystal::Settings {
            preferred_hall_index: Some(index),
            ..settings()
        };
        let r = crystal::run(&ctx, &conv, &groups, &wyckoff, s).unwrap();
        assert_eq!(r.selected().hall_index, index);
        assert_eq!(r.international_number(), 227);
        assert!(r.matches().entries().iter().any(|e| e.hall_index == 525));
        assert!(r.matches().entries().iter().any(|e| e.hall_index == 526));
        check_physical(&r, &groups);
    }
    for (index, code) in [
        (1, "UNSUPPORTED"),
        (0, "INVALID_INPUT"),
        (531, "INVALID_INPUT"),
    ] {
        assert_eq!(
            crystal::run(
                &ctx,
                &conv,
                &groups,
                &wyckoff,
                crystal::Settings {
                    preferred_hall_index: Some(index),
                    ..settings()
                }
            )
            .unwrap_err()
            .code(),
            code
        );
    }
}

#[test]
fn every_aggregate_ceiling_is_exact_and_one_short_never_returns_partial_labels() {
    let ctx = Ctx::new().with_memory_limit(0);
    let groups = hall::run(&ctx).unwrap();
    let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
    let conv = convert(&ctx, &motif(&ctx, "fcc", false));
    let r = crystal::run(&ctx, &conv, &groups, &wyckoff, settings()).unwrap();
    let d = r.diagnostics();
    assert_eq!(d.validation_steps_bound, 192 * 16 * 5);
    assert_eq!(d.site_tests, 192 * 16);
    assert_eq!(d.permutation_products, 192 * 192 * 4);
    assert_eq!(d.point_pair_tests, 192 * 191 / 2 * 4);
    let exact = crystal::Settings {
        max_validation_steps: d.validation_steps_bound,
        max_site_tests: d.site_tests,
        max_permutation_products: d.permutation_products,
        points: wyckoff::site::Settings {
            max_pair_tests: d.point_pair_tests,
            max_projector_tests: d.projector_tests,
            ..settings().points
        },
        ..settings()
    };
    let same = crystal::run(&ctx, &conv, &groups, &wyckoff, exact).unwrap();
    assert_eq!(same.sites(), r.sites());
    assert_eq!(same.diagnostics(), d);
    for short in [
        crystal::Settings {
            max_validation_steps: d.validation_steps_bound - 1,
            ..exact
        },
        crystal::Settings {
            max_site_tests: d.site_tests - 1,
            ..exact
        },
        crystal::Settings {
            max_permutation_products: d.permutation_products - 1,
            ..exact
        },
        crystal::Settings {
            points: wyckoff::site::Settings {
                max_pair_tests: d.point_pair_tests - 1,
                ..exact.points
            },
            ..exact
        },
        crystal::Settings {
            points: wyckoff::site::Settings {
                max_projector_tests: d.projector_tests - 1,
                ..exact.points
            },
            ..exact
        },
    ] {
        assert_eq!(
            crystal::run(&ctx, &conv, &groups, &wyckoff, short)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_tolerances_and_zero_origin_work_are_refused() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
    let conv = convert(&ctx, &motif(&ctx, "fcc", false));
    for tolerance in [f64::NAN, 0., -1., 100.] {
        let s = crystal::Settings {
            cartesian_tolerance: Length::bohr(tolerance),
            ..settings()
        };
        assert_eq!(
            crystal::run(&ctx, &conv, &groups, &wyckoff, s)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let s = crystal::Settings {
        points: wyckoff::site::Settings {
            fractional_tolerance: f64::NAN,
            ..settings().points
        },
        ..settings()
    };
    assert_eq!(
        crystal::run(&ctx, &conv, &groups, &wyckoff, s)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let s = crystal::Settings {
        origin: origin::Settings {
            max_candidates: 0,
            ..settings().origin
        },
        ..settings()
    };
    assert_eq!(
        crystal::run(&ctx, &conv, &groups, &wyckoff, s)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
}

struct CancelFinal(Ctx, usize);
impl ProgressSink for CancelFinal {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with("hall-crystal") && p.iteration == Some(self.1 as u64) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_the_final_site_discards_the_whole_assignment() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
    let conv = convert(&ctx, &motif(&ctx, "fcc", false));
    let child = ctx.child("cancel").with_progress(Arc::new(CancelFinal(
        ctx.child("token"),
        conv.crystal().sites().len(),
    )));
    assert_eq!(
        crystal::run(&child, &conv, &groups, &wyckoff, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        crystal::run(&ctx, &conv, &groups, &wyckoff, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn shears_handedness_site_order_and_threads_preserve_physical_assignment() {
    let mut baseline = None;
    for threads in [1, 2, 8] {
        let snapshot = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let groups = hall::run(&ctx).unwrap();
                let wyckoff = wyckoff::run(&ctx, &groups).unwrap();
                let conv = convert(&ctx, &motif(&ctx, "rocksalt", true));
                let r = crystal::run(&ctx, &conv, &groups, &wyckoff, settings()).unwrap();
                assert_eq!(r.international_number(), 225);
                assert_eq!(
                    r.sites()
                        .iter()
                        .map(|s| s.equivalent_site)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    2
                );
                assert!(r.sites().iter().all(|s| s.point.multiplicity == 4));
                check_physical(&r, &groups);
                (
                    r.crystal().to_json(&ctx).unwrap(),
                    r.selected(),
                    r.sites().to_vec(),
                    r.diagnostics(),
                )
            });
        if let Some(expected) = &baseline {
            assert_eq!(&snapshot, expected);
        } else {
            baseline = Some(snapshot);
        }
    }
}
