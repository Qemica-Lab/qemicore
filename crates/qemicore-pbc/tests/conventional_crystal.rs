//! Expanded motifs checked by independent reconstruction and fresh native search.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    conventional::{
        self, Centering,
        crystal::{Conversion, Settings},
    },
    niggli, primitive,
    spacegroup::{self, SearchLimits},
};

const SETTINGS: Settings = Settings {
    basis: conventional::Settings {
        niggli: niggli::Settings {
            relative_tolerance: 1e-10,
            max_steps: 10_000,
        },
        max_plane_steps: 10_000,
    },
    site_tolerance: Length::bohr(1e-9),
    max_matching_steps: 1_000_000_000,
};

fn input(vectors: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn fcc(second: Option<(u32, f64)>, left: bool) -> Crystal {
    let shifts = [[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];
    let origin = [-0.13, 0.27, 1.11];
    let mut sites = Vec::new();
    for (z, offset) in std::iter::once((14, 0.)).chain(second) {
        for t in shifts {
            sites.push(Site {
                z,
                fractional: std::array::from_fn(|i| origin[i] + offset + t[i]),
            });
        }
    }
    input(
        [
            [2., 0., 0.],
            [0., 2., 0.],
            [0., 0., if left { -2. } else { 2. }],
        ],
        sites,
    )
}

fn positions(p: &primitive::Reduction<'_>, out: &Conversion<'_>) {
    let n = out.basis().index as usize;
    assert_eq!(out.crystal().sites().len(), n * p.crystal().sites().len());
    let mut maximum = 0.0_f64;
    for (i, site) in out.crystal().sites().iter().enumerate() {
        let (source, coset) = out.source(i).unwrap();
        assert_eq!((source, coset), (i / n, i % n));
        let old = &p.crystal().sites()[source];
        assert_eq!(site.z, old.z);
        let a = p.crystal().lattice().cartesian(old.fractional).unwrap();
        let b = out.crystal().lattice().cartesian(site.fractional).unwrap();
        let shift = out.basis().translation_numerators[coset]
            .map(|x| x as f64 / f64::from(out.basis().index));
        let t = out.crystal().lattice().cartesian(shift).unwrap();
        let residual = (b.x - (a.x + t.x))
            .hypot(b.y - (a.y + t.y))
            .hypot(b.z - (a.z + t.z));
        assert!(residual <= SETTINGS.site_tolerance.as_bohr());
        maximum = maximum.max(residual);
        // Every translated output position maps to the same primitive site,
        // independently using lattice coordinate maps rather than the cofactor.
        let back = p.crystal().lattice().fractional(b).unwrap();
        for (x, y) in back.into_iter().zip(old.fractional) {
            let delta = x - y;
            assert!((delta - delta.round()).abs() < 1e-10);
        }
    }
    assert_eq!(
        maximum.to_bits(),
        out.max_cartesian_residual().as_bohr().to_bits()
    );
    assert!(out.source(out.crystal().sites().len()).is_none());
    assert!(out.source(usize::MAX).is_none());
    assert!(out.crystal().lattice().is_right_handed());
}

fn compare_detected(ctx: &Ctx, out: &Conversion<'_>) {
    let detected = spacegroup::detect(
        ctx,
        out.crystal(),
        Length::bohr(1e-7),
        SearchLimits::default(),
    )
    .unwrap();
    assert_eq!(detected.operations().len(), out.operations().len());
    for a in out.operations() {
        assert_eq!(
            detected
                .operations()
                .iter()
                .filter(|b| {
                    a.rotation == b.rotation
                        && a.translation.iter().zip(b.translation).all(|(&x, y)| {
                            let d = x - y;
                            (d - d.round()).abs() < 1e-10
                        })
                })
                .count(),
            1
        );
    }
    let pure = out
        .operations()
        .iter()
        .filter(|o| o.rotation == [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        .count();
    assert_eq!(pure, out.basis().index as usize);
}

#[test]
fn fcc_diamond_and_binary_motifs_preserve_elements_origins_and_complete_affine_groups() {
    for second in [None, Some((14, 0.25)), Some((8, 0.5))] {
        for left in [false, true] {
            let ctx = Ctx::new();
            let c = fcc(second, left);
            let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
            let old_hash = p.crystal().content_hash(&ctx).unwrap();
            let out = conventional::crystal::run(&ctx, &p, SETTINGS).unwrap();
            assert_eq!(out.basis().centering, Centering::F);
            assert_eq!(out.basis().index, 4);
            assert_eq!(out.operations().len(), 192);
            positions(&p, &out);
            compare_detected(&ctx, &out);
            assert_eq!(old_hash, p.crystal().content_hash(&ctx).unwrap());
            let back = primitive::run(
                &ctx,
                out.crystal(),
                Length::bohr(1e-7),
                SearchLimits::default(),
            )
            .unwrap();
            assert_eq!(back.multiplicity(), 4);
            assert_eq!(back.crystal().sites().len(), p.crystal().sites().len());
            assert!(
                (back.crystal().lattice().volume_bohr3() / p.crystal().lattice().volume_bohr3()
                    - 1.)
                    .abs()
                    < 1e-10
            );
        }
    }
}

fn rhombohedral() -> Crystal {
    input(
        [[2., 0., 0.], [-1., 3_f64.sqrt(), 0.], [0., 0., 5.]],
        [
            [0.; 3],
            [2. / 3., 1. / 3., 1. / 3.],
            [1. / 3., 2. / 3., 2. / 3.],
        ]
        .map(|t| Site {
            z: 14,
            fractional: [t[0] + 17. / 29., t[1] - 13. / 31., t[2] + 2. / 7.],
        })
        .to_vec(),
    )
}

#[test]
fn rhombohedral_fractional_cosets_reconstruct_and_recover_the_native_group() {
    let ctx = Ctx::new();
    let c = rhombohedral();
    let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    let out = conventional::crystal::run(&ctx, &p, SETTINGS).unwrap();
    assert_eq!(out.basis().centering, Centering::R);
    assert_eq!(out.basis().index, 3);
    assert_eq!(out.operations().len(), 36);
    positions(&p, &out);
    compare_detected(&ctx, &out);
}

#[test]
fn work_refusal_bad_tolerance_and_cancellation_release_temporary_storage() {
    let ctx = Ctx::new();
    let c = fcc(None, false);
    let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    let baseline = ctx.memory().used();
    let out = conventional::crystal::run(&ctx, &p, SETTINGS).unwrap();
    let needed = out.matching_steps_bound();
    assert_eq!(needed, 192 * 16 * 5);
    drop(out);
    let exact = Settings {
        max_matching_steps: needed,
        ..SETTINGS
    };
    drop(conventional::crystal::run(&ctx, &p, exact).unwrap());
    assert!(
        conventional::crystal::run(
            &ctx,
            &p,
            Settings {
                max_matching_steps: needed - 1,
                ..SETTINGS
            }
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), baseline);
    for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            conventional::crystal::run(
                &ctx,
                &p,
                Settings {
                    site_tolerance: Length::bohr(tolerance),
                    ..SETTINGS
                }
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), baseline);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        conventional::crystal::run(&ctx, &p, SETTINGS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), baseline);
}

#[test]
fn expanded_crystal_and_conjugated_group_are_identical_across_thread_counts() {
    let ctx = Ctx::new();
    let c = rhombohedral();
    let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    let mut expected = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let out = pool
            .install(|| conventional::crystal::run(&ctx, &p, SETTINGS))
            .unwrap();
        let fingerprint = (
            out.crystal().to_json(&ctx).unwrap(),
            serde_json::to_string(out.operations()).unwrap(),
            out.basis().transform,
            out.max_cartesian_residual().as_bohr().to_bits(),
        );
        if let Some(ref expected) = expected {
            assert_eq!(&fingerprint, expected);
        } else {
            expected = Some(fingerprint);
        }
    }
}
