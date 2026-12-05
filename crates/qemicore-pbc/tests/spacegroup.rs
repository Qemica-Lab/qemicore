//! Native cell-preserving operation search, known groups and refusal boundaries.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    kpoints::{self, Centering, MeshSpec},
    spacegroup::{self, Detection, SearchLimits},
};

const CUBE: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
fn crystal(vectors: [[f64; 3]; 3], sites: Vec<Site>, periodic: [bool; 3]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap(),
        periodic,
        sites,
    )
    .unwrap()
}
fn mono(vectors: [[f64; 3]; 3]) -> Crystal {
    crystal(
        vectors,
        vec![Site {
            z: 14,
            fractional: [0.; 3],
        }],
        [true; 3],
    )
}
fn detect(c: &Crystal) -> Detection {
    spacegroup::detect(&Ctx::new(), c, Length::bohr(1e-7), SearchLimits::default()).unwrap()
}
fn fcc() -> Vec<Site> {
    [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]]
        .map(|fractional| Site { z: 14, fractional })
        .to_vec()
}

#[test]
fn bravais_metric_classes_give_known_operation_counts() {
    for (basis, count) in [
        (CUBE, 48),
        ([[1., 0., 0.], [0., 1., 0.], [0., 0., 2.]], 16),
        ([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]], 8),
        (
            [[1., 0., 0.], [-0.5, 3.0_f64.sqrt() / 2., 0.], [0., 0., 2.]],
            24,
        ),
        ([[1., 0., 0.], [0., 2., 0.], [0.3, 0., 3.]], 4),
        ([[1., 0., 0.], [0.2, 1.3, 0.], [0.3, 0.4, 1.7]], 2),
    ] {
        let d = detect(&mono(basis));
        assert_eq!(d.operations().len(), count, "{basis:?}");
        assert!(d.vector_trials() > 0 && d.rotation_trials() > 0 && d.site_tests() > 0);
    }
}

#[test]
fn conventional_centering_translations_are_discovered_not_assumed() {
    let bcc = vec![
        Site {
            z: 14,
            fractional: [0.; 3],
        },
        Site {
            z: 14,
            fractional: [0.5; 3],
        },
    ];
    assert_eq!(
        detect(&crystal(CUBE, bcc, [true; 3])).operations().len(),
        96
    );
    let d = detect(&crystal(CUBE, fcc(), [true; 3]));
    assert_eq!(d.operations().len(), 192);
    let translations = d
        .operations()
        .iter()
        .filter(|o| o.rotation == [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        .count();
    assert_eq!(translations, 4);
}

#[test]
fn diamond_and_binary_tetrahedral_motifs_select_different_affine_groups() {
    let mut diamond = fcc();
    diamond.extend(fcc().into_iter().map(|s| Site {
        z: 14,
        fractional: s.fractional.map(|f| f + 0.25),
    }));
    assert_eq!(
        detect(&crystal(CUBE, diamond, [true; 3]))
            .operations()
            .len(),
        192
    );
    let mut binary = fcc();
    binary.extend(fcc().into_iter().map(|s| Site {
        z: 8,
        fractional: s.fractional.map(|f| f + 0.25),
    }));
    let d = detect(&crystal(CUBE, binary, [true; 3]));
    assert_eq!(d.operations().len(), 96);
    assert!(
        !d.operations()
            .iter()
            .any(|o| o.rotation == [[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    );
}

#[test]
fn atomic_decoration_breaks_lattice_symmetry_without_inventing_an_element_mapping() {
    let sites = vec![
        Site {
            z: 1,
            fractional: [0.; 3],
        },
        Site {
            z: 8,
            fractional: [0.123, 0.234, 0.345],
        },
        Site {
            z: 14,
            fractional: [0.19, 0.37, 0.11],
        },
    ];
    let d = detect(&crystal(CUBE, sites, [true; 3]));
    assert_eq!(d.operations().len(), 1);
}

#[test]
fn sheared_equivalent_cells_require_and_find_integer_entries_beyond_one() {
    let c = mono([[1., 0., 0.], [2., 1., 0.], [0., 0., 1.]]);
    let d = detect(&c);
    assert_eq!(d.operations().len(), 48);
    assert!(
        d.operations()
            .iter()
            .any(|o| o.rotation.iter().flatten().any(|x| x.abs() > 1))
    );
    let mesh = kpoints::build_detected(
        &Ctx::new(),
        &c,
        MeshSpec {
            divisions: [3; 3],
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
        false,
        Length::bohr(1e-7),
        SearchLimits::default(),
    )
    .unwrap();
    assert_eq!(mesh.points().len(), 4);
}

#[test]
fn origin_shifts_site_order_and_integer_wrapping_preserve_the_detected_group() {
    let mut sites = fcc();
    for site in &mut sites {
        site.fractional = site.fractional.map(|f| f + 0.125);
    }
    let a = detect(&crystal(CUBE, sites.clone(), [true; 3]));
    sites.reverse();
    for site in &mut sites {
        site.fractional = site.fractional.map(|f| f + 2.);
    }
    let b = detect(&crystal(CUBE, sites, [true; 3]));
    assert_eq!(a, b);
    assert_eq!(a.operations().len(), 192);
    assert!(
        a.operations()
            .iter()
            .any(|o| o.translation.iter().any(|t| t.abs() > 0.))
    );
}

#[test]
fn lab_rotation_and_left_handed_input_do_not_lose_operations() {
    let angle = 0.37_f64;
    let (s, c) = angle.sin_cos();
    assert_eq!(
        detect(&mono([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]))
            .operations()
            .len(),
        48
    );
    assert_eq!(
        detect(&mono([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]]))
            .operations()
            .len(),
        48
    );
}

#[test]
fn nonperiodic_translations_are_retained_and_periodic_axes_are_not_mixed() {
    let c = crystal(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 4.]],
        vec![Site {
            z: 14,
            fractional: [0., 0., 0.5],
        }],
        [true, true, false],
    );
    let d = detect(&c);
    assert_eq!(d.operations().len(), 16);
    assert!(
        d.operations()
            .iter()
            .any(|o| (o.translation[2] - 1.).abs() < 1e-12)
    );
    for op in d.operations() {
        assert_eq!(
            [
                op.rotation[0][2],
                op.rotation[1][2],
                op.rotation[2][0],
                op.rotation[2][1]
            ],
            [0; 4]
        );
    }
}

#[test]
fn work_limits_refuse_partial_searches_and_do_not_change_a_completed_answer() {
    let ctx = Ctx::new();
    let c = mono(CUBE);
    let d = detect(&c);
    let exact = SearchLimits {
        vector_trials: d.vector_trials(),
        rotation_trials: d.rotation_trials(),
        site_tests: d.site_tests(),
    };
    assert_eq!(
        d,
        spacegroup::detect(&ctx, &c, Length::bohr(1e-7), exact).unwrap()
    );
    for limits in [
        SearchLimits {
            vector_trials: exact.vector_trials - 1,
            ..exact
        },
        SearchLimits {
            rotation_trials: exact.rotation_trials - 1,
            ..exact
        },
        SearchLimits {
            site_tests: exact.site_tests - 1,
            ..exact
        },
    ] {
        assert_eq!(
            spacegroup::detect(&ctx, &c, Length::bohr(1e-7), limits)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        spacegroup::detect(
            &ctx,
            &mono([[1., 0., 0.], [2000., 1., 0.], [0., 0., 1.]]),
            Length::bohr(1e-7),
            SearchLimits::default()
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
    let mut supercell = Vec::new();
    for x in 0..3 {
        for y in 0..3 {
            for z in 0..3 {
                supercell.push(Site {
                    z: 14,
                    fractional: [x, y, z].map(|n| f64::from(n) / 3.),
                });
            }
        }
    }
    let err = spacegroup::detect(
        &ctx,
        &crystal(CUBE, supercell, [true; 3]),
        Length::bohr(1e-7),
        SearchLimits::default(),
    )
    .unwrap_err();
    assert_eq!(err.code(), "UNSUPPORTED");
    assert!(err.to_string().contains("384"), "{err}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ambiguous_tolerance_cannot_return_a_nonclosed_group() {
    let c = crystal(
        CUBE,
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 8,
                fractional: [0.001, 0., 0.],
            },
        ],
        [true; 3],
    );
    let err = spacegroup::detect(
        &Ctx::new(),
        &c,
        Length::bohr(0.0015),
        SearchLimits::default(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("not closed"), "{err}");
    assert_eq!(detect(&c).operations().len(), 8);
}

#[test]
fn cancellation_and_both_candidate_and_site_storage_are_budgeted() {
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    let c = mono([[1., 0., 0.], [0., 1., 0.], [0., 0., 30.]]);
    assert_eq!(
        spacegroup::detect(&tiny, &c, Length::bohr(1e-7), SearchLimits::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let c = crystal(
        CUBE,
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            10000
        ],
        [true; 3],
    );
    assert_eq!(
        spacegroup::detect(&tiny, &c, Length::bohr(1e-7), SearchLimits::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    tiny.cancel_token().cancel();
    assert_eq!(
        spacegroup::detect(&tiny, &c, Length::bohr(1e-7), SearchLimits::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn invalid_tolerances_limits_and_unresolved_site_coordinates_are_refused() {
    for tol in [0., -1., f64::NAN, f64::INFINITY, 0.25] {
        assert!(
            spacegroup::detect(
                &Ctx::new(),
                &mono(CUBE),
                Length::bohr(tol),
                SearchLimits::default()
            )
            .is_err()
        );
    }
    assert!(
        spacegroup::detect(
            &Ctx::new(),
            &mono(CUBE),
            Length::bohr(1e-7),
            SearchLimits {
                site_tests: 0,
                ..SearchLimits::default()
            }
        )
        .is_err()
    );
    let c = crystal(
        CUBE,
        vec![Site {
            z: 1,
            fractional: [4_503_599_627_370_496., 0., 0.],
        }],
        [true; 3],
    );
    assert!(
        spacegroup::detect(&Ctx::new(), &c, Length::bohr(1e-7), SearchLimits::default()).is_err()
    );
}

#[test]
fn detected_operations_feed_the_existing_mesh_and_reproducibility_contract() {
    let ctx = Ctx::new();
    let c = mono(CUBE);
    let s = MeshSpec {
        divisions: [4; 3],
        centering: Centering::Gamma,
        half_shift: [false; 3],
    };
    let d = detect(&c);
    let manual = kpoints::build(&ctx, &c, s, d.operations(), false, Length::bohr(1e-7)).unwrap();
    let automatic = kpoints::build_detected(
        &ctx,
        &c,
        s,
        false,
        Length::bohr(1e-7),
        SearchLimits::default(),
    )
    .unwrap();
    assert_eq!(manual, automatic);
    assert_eq!(automatic.points().len(), 10);
    let expected = automatic.content_hash(&ctx).unwrap();
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            kpoints::build_detected(
                &ctx,
                &c,
                s,
                false,
                Length::bohr(1e-7),
                SearchLimits::default(),
            )
            .unwrap()
            .content_hash(&ctx)
            .unwrap()
        });
        assert_eq!(result, expected);
    }
}

/// α-quartz, P3₂21: three Si on `(x, 0, 0)` and six O on a general position,
/// with every coordinate rounded to `digits` decimals as a structure file
/// writes it.
fn quartz(digits: i32) -> Crystal {
    let round = |v: f64| {
        let scale = 10_f64.powi(digits);
        (v.rem_euclid(1.0) * scale).round() / scale
    };
    let (a, c) = (9.289_894, 10.214_703);
    let (xs, x, y, z, t) = (0.4697, 0.4135, 0.2669, 0.1191, 2.0 / 3.0);
    let silicon = [[xs, 0.0, 0.0], [0.0, xs, t], [-xs, -xs, 2.0 * t]];
    let oxygen = [
        [x, y, z],
        [-y, x - y, z + t],
        [y - x, -x, z + 2.0 * t],
        [y, x, 4.0 * t - z],
        [x - y, -y, -z],
        [-x, y - x, 2.0 * t - z],
    ];
    let sites = silicon
        .iter()
        .map(|f| (14, f))
        .chain(oxygen.iter().map(|f| (8, f)))
        .map(|(z, f)| Site {
            z,
            fractional: f.map(round),
        })
        .collect();
    let half = a / 2.0;
    crystal(
        [
            [half, -half * 3_f64.sqrt(), 0.0],
            [half, half * 3_f64.sqrt(), 0.0],
            [0.0, 0.0, c],
        ],
        sites,
        [true; 3],
    )
}

#[test]
fn screw_translations_read_from_rounded_coordinates_still_close() {
    // A third written to ten digits is 3e-11 from the third two screw
    // operations compose to. The operations each carry the sites onto sites
    // within the tolerance, and the group they form is the crystal's.
    for digits in [16, 10, 8] {
        let detection = spacegroup::detect(
            &Ctx::new(),
            &quartz(digits),
            Length::bohr(1e-6),
            SearchLimits::default(),
        )
        .unwrap();
        assert_eq!(detection.operations().len(), 6, "{digits} digits");
    }
    // Coordinates rounded past the site tolerance carry no screw axis: the
    // operations found are the ones the stored sites obey, never a group
    // completed by symmetrising them.
    let coarse = spacegroup::detect(
        &Ctx::new(),
        &quartz(4),
        Length::bohr(1e-6),
        SearchLimits::default(),
    )
    .unwrap();
    assert!(coarse.operations().len() < 6);
}
