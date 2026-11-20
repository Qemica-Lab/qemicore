//! Primitive-cell tests use independent volume, lattice and motif reconstruction.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site, point_group, primitive,
    spacegroup::{self, SearchLimits},
};

const CUBE: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const FCC: [[f64; 3]; 4] = [[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]];

fn crystal(vectors: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn sites(positions: &[[f64; 3]]) -> Vec<Site> {
    positions
        .iter()
        .map(|&fractional| Site { z: 14, fractional })
        .collect()
}

fn reduce<'a>(ctx: &'a Ctx, c: &Crystal) -> primitive::Reduction<'a> {
    primitive::run(ctx, c, Length::bohr(1e-7), SearchLimits::default()).unwrap()
}

fn check_mapping(c: &Crystal, r: &primitive::Reduction<'_>) {
    let m = f64::from(r.multiplicity());
    assert!((c.lattice().volume_bohr3() - m * r.crystal().lattice().volume_bohr3()).abs() < 2e-12);
    assert_eq!(
        c.lattice().is_right_handed(),
        r.crystal().lattice().is_right_handed()
    );
    assert_eq!(
        c.sites().len(),
        r.crystal().sites().len() * r.multiplicity() as usize
    );
    let h = r.numerator();
    let determinant = h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
        - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
        + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
    assert_eq!(determinant, i64::from(r.multiplicity()).pow(2));
    for (i, site) in c.sites().iter().enumerate() {
        let target = r.crystal().sites()[r.mapping()[i]];
        assert_eq!(target.z, site.z);
        let p = c.lattice().cartesian(site.fractional).unwrap();
        let f = r.crystal().lattice().fractional(p).unwrap();
        let delta = std::array::from_fn(|k| {
            let d = f[k] - target.fractional[k];
            d - d.round()
        });
        let d = r.crystal().lattice().cartesian(delta).unwrap();
        assert!(d.x.hypot(d.y).hypot(d.z) < 2e-12);
    }
    for (i, &source) in r.representatives().iter().enumerate() {
        assert_eq!(r.mapping()[source], i);
        assert!(!r.mapping()[..source].contains(&i));
    }
    assert!(r.max_site_residual().as_bohr() < 2e-12);
}

#[test]
fn conventional_centerings_reduce_with_exact_multiplicity_and_site_mapping() {
    let ctx = Ctx::new();
    let cases = [
        vec![[0., 0., 0.]],
        vec![[0., 0., 0.], [0., 0.5, 0.5]],
        vec![[0., 0., 0.], [0.5, 0., 0.5]],
        vec![[0., 0., 0.], [0.5, 0.5, 0.]],
        vec![[0., 0., 0.], [0.5, 0.5, 0.5]],
        FCC.to_vec(),
    ];
    for positions in cases {
        let c = crystal(CUBE, sites(&positions));
        let r = reduce(&ctx, &c);
        assert_eq!(r.multiplicity() as usize, positions.len());
        assert_eq!(r.crystal().sites().len(), 1);
        check_mapping(&c, &r);
    }
    let c = crystal(
        [[1., 0., 0.], [-0.5, 3_f64.sqrt() / 2., 0.], [0., 0., 2.]],
        sites(&[
            [0., 0., 0.],
            [2. / 3., 1. / 3., 1. / 3.],
            [1. / 3., 2. / 3., 2. / 3.],
        ]),
    );
    let r = reduce(&ctx, &c);
    assert_eq!(r.multiplicity(), 3);
    check_mapping(&c, &r);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_denominator_supercell_recovers_rotations_hidden_by_input_lattice() {
    let ctx = Ctx::new();
    let positions: Vec<_> = (0..2)
        .flat_map(|i| (0..3).map(move |j| [f64::from(i) / 2., f64::from(j) / 3., 0.]))
        .collect();
    let c = crystal(
        [[2., 0., 0.], [0., 3., 0.], [0., 0., 1.]],
        sites(&positions),
    );
    let original =
        spacegroup::detect(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    assert_eq!(
        point_group::from_detection(&ctx, &original).unwrap().symbol,
        "mmm"
    );
    let r = reduce(&ctx, &c);
    assert_eq!(r.multiplicity(), 6);
    assert_eq!(r.numerator(), [[3, 0, 0], [0, 2, 0], [0, 0, 6]]);
    assert_eq!(
        point_group::from_detection(&ctx, r.symmetry())
            .unwrap()
            .symbol,
        "m-3m"
    );
    check_mapping(&c, &r);
    let again = reduce(&ctx, r.crystal());
    assert_eq!(again.multiplicity(), 1);
    check_mapping(r.crystal(), &again);
}

#[test]
fn diamond_and_binary_motifs_preserve_distinct_primitive_sites() {
    let ctx = Ctx::new();
    for (z, symbol) in [(14, "m-3m"), (8, "-43m")] {
        let mut motif = sites(&FCC);
        motif.extend(FCC.map(|p| Site {
            z,
            fractional: p.map(|v| v + 0.25),
        }));
        let c = crystal(CUBE, motif);
        let r = reduce(&ctx, &c);
        assert_eq!(r.multiplicity(), 4);
        assert_eq!(r.crystal().sites().len(), 2);
        assert_eq!(r.representatives(), &[0, 4]);
        assert_eq!(
            point_group::from_detection(&ctx, r.symmetry())
                .unwrap()
                .symbol,
            symbol
        );
        check_mapping(&c, &r);
    }
}

#[test]
fn shifted_reordered_sheared_and_left_handed_cells_reconstruct_without_standardization() {
    let ctx = Ctx::new();
    // New basis A U, with det U = -1; inverse coordinate map U^-1 is explicit.
    let vectors = [[1., 0., 0.], [2., 1., 0.], [0., 0., -1.]];
    let motif = FCC
        .into_iter()
        .rev()
        .map(|p| {
            let p = std::array::from_fn::<_, 3, _>(|i| p[i] + [0.13, 0.27, 0.39][i]);
            Site {
                z: 14,
                fractional: [p[0] - 2. * p[1] + 2., p[1] - 3., -p[2] + 1.],
            }
        })
        .collect();
    let c = crystal(vectors, motif);
    let r = reduce(&ctx, &c);
    assert_eq!(r.multiplicity(), 4);
    assert!(!r.crystal().lattice().is_right_handed());
    check_mapping(&c, &r);
}

#[test]
fn mixed_species_prevent_false_translation_reduction_and_duplicates_are_refused() {
    let ctx = Ctx::new();
    let c = crystal(
        CUBE,
        vec![
            Site {
                z: 14,
                fractional: [0.; 3],
            },
            Site {
                z: 8,
                fractional: [0.5; 3],
            },
        ],
    );
    let r = reduce(&ctx, &c);
    assert_eq!(r.multiplicity(), 1);
    assert_eq!(r.crystal().sites().len(), 2);
    check_mapping(&c, &r);
    drop(r);
    let duplicates = crystal(CUBE, sites(&[[0.; 3], [0.; 3]]));
    assert!(
        primitive::run(
            &ctx,
            &duplicates,
            Length::bohr(1e-7),
            SearchLimits::default()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_limits_tolerances_periodicity_memory_and_cancellation_return_no_cell() {
    let ctx = Ctx::new();
    let c = crystal(CUBE, sites(&FCC));
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, 1.] {
        assert!(
            primitive::run(&ctx, &c, Length::bohr(tolerance), SearchLimits::default()).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let limits = SearchLimits {
        vector_trials: 1,
        ..SearchLimits::default()
    };
    assert!(primitive::run(&ctx, &c, Length::bohr(1e-7), limits).is_err());
    let slab = Crystal::new(&ctx, *c.lattice(), [true, true, false], c.sites().to_vec()).unwrap();
    assert!(primitive::run(&ctx, &slab, Length::bohr(1e-7), SearchLimits::default()).is_err());
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    let large = crystal(
        CUBE,
        vec![
            Site {
                z: 14,
                fractional: [0.; 3]
            };
            10_000
        ],
    );
    assert_eq!(
        primitive::run(&tiny, &large, Length::bohr(1e-7), SearchLimits::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    tiny.cancel_token().cancel();
    assert_eq!(
        primitive::run(&tiny, &c, Length::bohr(1e-7), SearchLimits::default())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn primitive_representation_and_mapping_are_thread_identical() {
    let calculate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let c = crystal(CUBE, sites(&FCC));
                let r = reduce(&ctx, &c);
                (
                    r.crystal().to_json(&ctx).unwrap(),
                    r.mapping().to_vec(),
                    r.numerator(),
                    r.max_site_residual().as_bohr().to_bits(),
                )
            })
    };
    assert_eq!(calculate(1), calculate(2));
    assert_eq!(calculate(1), calculate(8));
}
