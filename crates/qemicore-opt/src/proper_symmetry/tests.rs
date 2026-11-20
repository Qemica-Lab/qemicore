use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::sync::Arc;

fn settings() -> Settings {
    Settings {
        rms_tolerance_bohr: 1e-7,
        max_search_nodes: 1_000_000,
        max_group_order: 256,
        max_group_products: 65_536,
    }
}
fn molecule(sites: &[(u32, [f64; 3])]) -> Molecule {
    let electrons: u32 = sites.iter().map(|(z, _)| z).sum();
    Molecule::new(
        sites
            .iter()
            .map(|&(z, p)| Atom {
                z,
                position: Point::bohr(p[0], p[1], p[2]),
            })
            .collect(),
        0,
        1 + electrons % 2,
    )
    .unwrap()
}
fn tetrahedron() -> Molecule {
    molecule(&[
        (6, [0., 0., 0.]),
        (1, [1., 1., 1.]),
        (1, [1., -1., -1.]),
        (1, [-1., 1., -1.]),
        (1, [-1., -1., 1.]),
    ])
}
fn permutations(group: &Group) -> Vec<Vec<usize>> {
    group
        .operations()
        .iter()
        .map(|op| op.permutation.clone())
        .collect()
}
fn check(molecule: &Molecule, count: usize) -> Group {
    let group = run(&Ctx::new(), molecule, settings()).unwrap();
    assert_eq!(group.operations().len(), count);
    assert_eq!(group.group_products(), (count * count) as u64);
    assert_eq!(group.molecule(), molecule);
    assert_eq!(group.settings(), settings());
    for op in group.operations() {
        assert!(op.rms_error_bohr <= settings().rms_tolerance_bohr);
        assert!(op.maximum_error_bohr >= op.rms_error_bohr);
    }
    group
}

#[test]
fn atomic_linear_and_bent_permutation_images_are_complete() {
    check(&molecule(&[(2, [1e200, -1e200, 3.])]), 1);
    check(&molecule(&[(1, [0., 0., -1.]), (1, [0., 0., 1.])]), 2);
    check(&molecule(&[(1, [0., 0., -1.]), (9, [0., 0., 1.])]), 1);
    check(
        &molecule(&[(8, [0., 0., -2.]), (6, [0., 0., 0.]), (8, [0., 0., 2.])]),
        2,
    );
    check(
        &molecule(&[(8, [0., 0., 0.]), (1, [1., 1., 0.]), (1, [-1., 1., 0.])]),
        2,
    );
}

#[test]
fn methane_has_twelve_even_permutations_not_the_twenty_four_improper_group() {
    let group = check(&tetrahedron(), 12);
    for op in group.operations() {
        assert_eq!(op.permutation[0], 0);
        let inversions = (1..5)
            .flat_map(|i| (i + 1..5).map(move |j| (i, j)))
            .filter(|&(i, j)| op.permutation[i] > op.permutation[j])
            .count();
        assert_eq!(inversions % 2, 0);
    }
    let source = Source::new(&tetrahedron(), 1e-7).unwrap();
    let (rms, _) = fit(&Ctx::new(), &source, &[0, 2, 1, 3, 4]).unwrap();
    assert!(
        rms > 0.5,
        "reflection must not be accepted as a proper rotation"
    );
}

#[test]
fn planar_hexagon_and_octahedron_include_nonabelian_proper_operations() {
    let ring: Vec<_> = (0..6)
        .map(|i| {
            let a = f64::from(i) * std::f64::consts::TAU / 6.;
            (6, [a.cos(), a.sin(), 0.])
        })
        .collect();
    check(&molecule(&ring), 12);
    let octahedron: Vec<_> = (0..3)
        .flat_map(|axis| {
            [-1., 1.].map(move |s| {
                let mut p = [0.; 3];
                p[axis] = s;
                (2, p)
            })
        })
        .collect();
    check(&molecule(&octahedron), 24);
}

// Deliberately unpruned permutation oracle: no pair-distance or search-tree
// logic is shared. Proper-fit numerical kernel is shared, not a second solver.
fn brute(molecule: &Molecule, tolerance: f64) -> Vec<Vec<usize>> {
    fn enumerate(
        ctx: &Ctx,
        source: &Source,
        mol: &Molecule,
        tol: f64,
        map: &mut [usize],
        index: usize,
        out: &mut Vec<Vec<usize>>,
    ) {
        if index == map.len() {
            if map
                .iter()
                .enumerate()
                .all(|(i, &j)| mol.atoms[i].z == mol.atoms[j].z)
                && fit(ctx, source, map).unwrap().0 <= tol
            {
                out.push(map.to_vec());
            }
            return;
        }
        for j in index..map.len() {
            map.swap(index, j);
            enumerate(ctx, source, mol, tol, map, index + 1, out);
            map.swap(index, j);
        }
    }
    let source = Source::new(molecule, tolerance).unwrap();
    let mut out = Vec::new();
    enumerate(
        &Ctx::new(),
        &source,
        molecule,
        tolerance,
        &mut (0..molecule.len()).collect::<Vec<_>>(),
        0,
        &mut out,
    );
    out.sort();
    out
}

#[test]
fn distance_pruning_matches_every_unpruned_small_assignment() {
    for mol in [
        tetrahedron(),
        molecule(&[
            (2, [0., 0., 0.]),
            (2, [1.01, 0.7, 0.]),
            (2, [-1.2, 0.9, 0.]),
            (2, [0.1, -0.2, 1.4]),
        ]),
    ] {
        let group = run(&Ctx::new(), &mol, settings()).unwrap();
        assert_eq!(
            permutations(&group),
            brute(&mol, settings().rms_tolerance_bohr)
        );
    }
}

#[test]
fn full_tolerance_set_nonclosure_is_refused_without_subgroup_fallback() {
    let mol = molecule(&[(2, [0., 0., 0.]), (2, [2., 0., 0.]), (2, [1.01, 1.75, 0.])]);
    let settings = Settings {
        rms_tolerance_bohr: 0.008,
        ..settings()
    };
    let oracle = brute(&mol, settings.rms_tolerance_bohr);
    assert!(oracle.len() > 2 && oracle.len() < 6, "{oracle:?}");
    let ctx = Ctx::new();
    let error = run(&ctx, &mol, settings).unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(error.to_string().contains("must be closed"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fit_acceptance_uses_exact_rms_boundary_not_maximum_or_pruning_slack() {
    let mol = molecule(&[(8, [0., 0., 0.]), (1, [1., 1., 0.]), (1, [-1., 1.01, 0.])]);
    let source = Source::new(&mol, settings().rms_tolerance_bohr).unwrap();
    let (rms, maximum) = fit(&Ctx::new(), &source, &[0, 2, 1]).unwrap();
    assert!(rms > 1e-4 && maximum > rms);
    let exact = Settings {
        rms_tolerance_bohr: rms,
        ..settings()
    };
    let group = run(&Ctx::new(), &mol, exact).unwrap();
    assert_eq!(group.operations().len(), 2);
    assert_eq!(
        group.operations()[1].rms_error_bohr.to_bits(),
        rms.to_bits()
    );
    assert!(group.operations()[1].maximum_error_bohr > exact.rms_tolerance_bohr);
    let below = Settings {
        rms_tolerance_bohr: rms.next_down(),
        ..settings()
    };
    assert_eq!(run(&Ctx::new(), &mol, below).unwrap().operations().len(), 1);
    assert_eq!(permutations(&group), brute(&mol, rms));
}

#[test]
fn frame_site_and_scale_changes_preserve_the_conjugate_action() {
    let mol = tetrahedron();
    let group = check(&mol, 12);
    let order = [3, 0, 4, 1, 2];
    let mut inverse = [0; 5];
    for (i, &old) in order.iter().enumerate() {
        inverse[old] = i;
    }
    let mut expected: Vec<_> = group
        .operations()
        .iter()
        .map(|op| {
            order
                .iter()
                .map(|&old| inverse[op.permutation[old]])
                .collect::<Vec<_>>()
        })
        .collect();
    expected.sort();
    for scale in [1e-100, 0.01, 1., 1e100] {
        let sites: Vec<_> = order
            .iter()
            .map(|&old| {
                let a = &mol.atoms[old];
                let p = [a.position.x, a.position.y, a.position.z];
                // Proper non-axis-aligned rotation, then translated/scaled frame.
                (
                    a.z,
                    [
                        scale * (0.6 * p[0] - 0.8 * p[1] + 3.),
                        scale * (0.8 * p[0] + 0.6 * p[1] - 7.),
                        scale * (p[2] + 2.),
                    ],
                )
            })
            .collect();
        let transformed = molecule(&sites);
        let result = run(
            &Ctx::new(),
            &transformed,
            Settings {
                rms_tolerance_bohr: scale * settings().rms_tolerance_bohr,
                ..settings()
            },
        )
        .unwrap();
        assert_eq!(permutations(&result), expected);
    }
}

#[test]
fn all_complete_work_ceilings_have_exact_boundaries_and_release_memory() {
    let mol = tetrahedron();
    let result = run(&Ctx::new(), &mol, settings()).unwrap();
    let exact = Settings {
        max_search_nodes: result.search_nodes(),
        max_group_order: 12,
        max_group_products: 144,
        ..settings()
    };
    assert_eq!(
        permutations(&run(&Ctx::new(), &mol, exact).unwrap()),
        permutations(&result)
    );
    for short in [
        Settings {
            max_search_nodes: exact.max_search_nodes - 1,
            ..exact
        },
        Settings {
            max_group_order: 11,
            ..exact
        },
        Settings {
            max_group_products: 143,
            ..exact
        },
    ] {
        let ctx = Ctx::new();
        assert_eq!(
            run(&ctx, &mol, short).unwrap_err().code(),
            "TARGET_UNREACHABLE"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_occupied_and_retained_parent_memory() {
    let mol = tetrahedron();
    let bytes = quote(mol.len(), settings()).unwrap().required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let group = run(&ctx, &mol, settings()).unwrap();
    assert_eq!(group.quote().required_bytes, bytes);
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        run(&ctx, &mol, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(group);
    assert_eq!(ctx.memory().used(), 0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, &mol, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &mol, settings()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    stage: u8,
}
impl ProgressSink for CancelAt {
    fn emit(&self, p: &Progress) {
        let cancel = match self.stage {
            0 => p.iteration == Some(0),
            1 => p.value.is_some(),
            2 => p.stage.ends_with("closure"),
            _ => p.fraction == Some(1.),
        };
        if cancel {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_at_entry_search_closure_and_return_releases_quota() {
    let mol = tetrahedron();
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx, &mol, settings()).unwrap_err().code(), "CANCELLED");
    for stage in 0..4 {
        let ctx = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: ctx.clone(),
            stage,
        });
        let ctx = ctx.with_progress(sink);
        assert_eq!(run(&ctx, &mol, settings()).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_unresolved_and_unrepresentable_sources_fail_closed() {
    let mol = tetrahedron();
    for bad in [
        Settings {
            rms_tolerance_bohr: f64::NAN,
            ..settings()
        },
        Settings {
            rms_tolerance_bohr: 0.,
            ..settings()
        },
        Settings {
            rms_tolerance_bohr: -1.,
            ..settings()
        },
        Settings {
            rms_tolerance_bohr: f64::INFINITY,
            ..settings()
        },
        Settings {
            max_search_nodes: 0,
            ..settings()
        },
        Settings {
            max_group_order: 0,
            ..settings()
        },
        Settings {
            max_group_order: MAX_GROUP_ORDER + 1,
            ..settings()
        },
        Settings {
            max_group_products: 0,
            ..settings()
        },
        Settings {
            rms_tolerance_bohr: 1e-20,
            ..settings()
        },
    ] {
        let ctx = Ctx::new();
        assert_eq!(run(&ctx, &mol, bad).unwrap_err().code(), "INVALID_INPUT");
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(quote(0, settings()).is_err());
    assert!(quote(129, settings()).is_err());
    for x in [f64::NAN, f64::INFINITY] {
        let mut bad = mol.clone();
        bad.atoms[0].position.x = x;
        assert!(run(&Ctx::new(), &bad, settings()).is_err());
    }
    let mut bad = mol.clone();
    bad.atoms[1].position = bad.atoms[2].position;
    assert!(run(&Ctx::new(), &bad, settings()).is_err());
    let mut bad_element = mol.clone();
    bad_element.atoms[0].z = 0;
    assert_eq!(
        run(&Ctx::new(), &bad_element, settings())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let huge = molecule(&[(2, [f64::MAX, 0., 0.]), (2, [-f64::MAX, 0., 0.])]);
    assert!(run(&Ctx::new(), &huge, settings()).is_err());
}

#[test]
fn maximum_depth_and_one_two_eight_workers_use_normal_stacks_and_identical_evidence() {
    let line = molecule(
        &(0..128)
            .map(|i| (2, [f64::from(i * i) / 16384., 0., 0.]))
            .collect::<Vec<_>>(),
    );
    check(&line, 1);
    let mol = tetrahedron();
    let reference = run(&Ctx::new(), &mol, settings()).unwrap();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &mol, settings()).unwrap()))
                .collect();
            for handle in handles {
                let group = handle.join().unwrap();
                assert_eq!(group.operations(), reference.operations());
                assert_eq!(group.search_nodes(), reference.search_nodes());
                assert_eq!(group.group_products(), reference.group_products());
            }
        });
    }
}
