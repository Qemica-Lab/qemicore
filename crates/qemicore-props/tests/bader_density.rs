//! Original analytic density fixtures, not imported chemical reference values.
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, Progress, ProgressSink},
    hash::{ContentHash, content_hash},
    units::Length,
};
use qemicore_props::bader::{
    Grid,
    periodic::{self, Convention, Density, Site},
};
use qemicore_tensor::{basis::Basis, complex::Complex, dense::Matrix};
use std::{
    f64::consts::{PI, TAU},
    sync::Arc,
};

fn point(p: [f64; 3]) -> [Length; 3] {
    p.map(Length::bohr)
}

struct Waves;
impl Basis for Waves {
    type Value = Complex;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"original two-wave population fixture", "test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        p: [Length; 3],
        out: &mut [Complex],
        _: Option<&mut [Complex]>,
    ) -> Result<()> {
        let (s, c) = p[0].as_bohr().sin_cos();
        out[0] = Complex::new(c, s) * Complex::real(1. / TAU.sqrt());
        out[1] = out[0].conj();
        Ok(())
    }
}

fn density(scale: f64) -> Matrix<Complex> {
    // psi = exp(ix) + i exp(-ix)/2; rho = (5/4 + sin(2x))/V.
    let mut p = Matrix::square(2);
    p.set(0, 0, Complex::real(scale));
    p.set(1, 1, Complex::real(0.25 * scale));
    p.set(0, 1, Complex::new(0., -0.5 * scale));
    p.set(1, 0, Complex::new(0., 0.5 * scale));
    p
}

fn fixture(nx: usize, shift: f64) -> (Grid, [Site; 2]) {
    let g = Grid::periodic(
        point([shift * TAU / nx as f64, 0., 0.]),
        point([TAU / nx as f64, 0.25, 0.25]),
        [nx, 4, 4],
    )
    .unwrap();
    let sites = [PI / 4., 5. * PI / 4.].map(|x| Site {
        position: point([x, 0., 0.]),
        reference_charge: 1.,
    });
    (g, sites)
}

fn run<'c>(
    ctx: &'c Ctx,
    p: &Matrix<Complex>,
    grid: &Grid,
    sites: &[Site],
    radius: f64,
) -> Result<periodic::Populations<'c>> {
    periodic::run(
        ctx,
        &Waves,
        Density::Total(p),
        grid,
        sites,
        Length::bohr(radius),
        Convention::AllElectron,
    )
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12, "{a} vs {b}");
}

#[test]
fn complex_interference_site_charges_and_refinement_match_independent_integrals() {
    let ctx = Ctx::new();
    for nx in [16, 32, 64] {
        for shift in [0., 3.] {
            let (grid, sites) = fixture(nx, shift);
            let p = density(1.);
            let r = run(&ctx, &p, &grid, &sites, 0.8).unwrap();
            assert_eq!(r.basins.len(), 2);
            assert_eq!(r.convention, Convention::AllElectron);
            assert_eq!(r.sites, sites);
            assert_eq!(r.grid.counts(), grid.counts());
            near(r.electrons, 1.25);
            near(r.cell_charge, 0.75);
            near(r.partition_difference, 0.);
            near(r.volume_difference_bohr3, 0.);
            near(r.unassigned_electrons, 0.);
            assert!(r.spin.is_none() && r.spins.is_none() && r.spin_partition_difference.is_none());
            for (basin, evidence) in r.basins.iter().zip(&r.association.basins) {
                near(basin.electrons, 0.625);
                near(basin.volume_bohr3, PI);
                assert!(!basin.maximum.boundary_maximum);
                let site = evidence.site.unwrap();
                let maximum = grid.point(basin.maximum.representative).unwrap();
                // Wrong complex contraction reverses the sine and these peaks.
                near(
                    (maximum[0].as_bohr() - sites[site].position[0].as_bohr()).sin(),
                    0.,
                );
                near(r.charges[site].unwrap(), 0.375);
            }
            drop(r);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn collinear_inputs_preserve_spin_and_explicit_valence_charge_convention() {
    let ctx = Ctx::new();
    let (grid, mut sites) = fixture(32, 0.);
    sites[0].reference_charge = 3.;
    sites[1].reference_charge = 2.;
    let alpha = density(1.);
    let beta = density(0.25);
    let r = periodic::run(
        &ctx,
        &Waves,
        Density::Collinear {
            alpha: &alpha,
            beta: &beta,
        },
        &grid,
        &sites,
        Length::bohr(0.8),
        Convention::ValenceOnly,
    )
    .unwrap();
    assert_eq!(r.convention, Convention::ValenceOnly);
    near(r.electrons, 1.5625);
    near(r.spin.unwrap(), 0.9375);
    near(r.cell_charge, 3.4375);
    near(r.spin_partition_difference.unwrap(), 0.);
    for (i, site) in sites.iter().enumerate() {
        near(r.charges[i].unwrap(), site.reference_charge - 0.78125);
        near(r.spins.as_ref().unwrap()[i].unwrap(), 0.46875);
        near(r.basins[i].spin.unwrap(), 0.46875);
    }
    let swapped = periodic::run(
        &ctx,
        &Waves,
        Density::Collinear {
            alpha: &beta,
            beta: &alpha,
        },
        &grid,
        &sites,
        Length::bohr(0.8),
        Convention::ValenceOnly,
    )
    .unwrap();
    near(swapped.electrons, r.electrons);
    near(swapped.spin.unwrap(), -r.spin.unwrap());
}

#[test]
fn incomplete_overlapping_and_duplicate_maxima_retain_raw_populations() {
    let ctx = Ctx::new();
    let (grid, sites) = fixture(32, 0.);
    let p = density(1.);
    let missing = run(&ctx, &p, &grid, &sites[..1], 0.8).unwrap();
    near(missing.unassigned_electrons, 0.625);
    near(missing.charges[0].unwrap(), 0.375);
    near(missing.cell_charge, -0.25);
    let overlapping = run(&ctx, &p, &grid, &[sites[0], sites[0]], 0.8).unwrap();
    near(overlapping.unassigned_electrons, 1.25);
    assert!(overlapping.charges.iter().all(Option::is_none));
    assert!(
        overlapping
            .association
            .basins
            .iter()
            .any(|b| b.overlapping_points > 0)
    );
    let duplicate = run(&ctx, &p, &grid, &sites[..1], 10.).unwrap();
    assert!(
        duplicate
            .association
            .basins
            .iter()
            .all(|b| b.multiple_maxima)
    );
    assert!(duplicate.charges[0].is_none());
    near(duplicate.unassigned_electrons, 1.25);
    let small_radius = run(&ctx, &p, &grid, &sites, 0.01).unwrap();
    assert!(small_radius.charges.iter().all(Option::is_none));
    assert!(
        small_radius
            .association
            .basins
            .iter()
            .all(|b| b.checked_points == 16 && b.outside_points == 15)
    );
}

struct Constant;
impl Basis for Constant {
    type Value = f64;
    fn dimension(&self) -> usize {
        1
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"constant", "test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        _: [Length; 3],
        out: &mut [f64],
        _: Option<&mut [f64]>,
    ) -> Result<()> {
        out[0] = 1.;
        Ok(())
    }
}

#[test]
fn real_scalar_flat_density_zero_spin_and_no_implicit_normalization() {
    let ctx = Ctx::new();
    let grid = Grid::periodic(point([0.; 3]), point([1.; 3]), [2; 3]).unwrap();
    let sites = [Site {
        position: point([0.; 3]),
        reference_charge: 5.,
    }];
    let mut p = Matrix::square(1);
    p.set(0, 0, 0.25);
    let r = periodic::run(
        &ctx,
        &Constant,
        Density::Collinear {
            alpha: &p,
            beta: &p,
        },
        &grid,
        &sites,
        Length::bohr(2.),
        Convention::AllElectron,
    )
    .unwrap();
    assert_eq!(r.basins.len(), 1);
    assert_eq!(r.basins[0].maximum.maximum_points, 8);
    near(r.electrons, 4.);
    near(r.spin.unwrap(), 0.);
    near(r.charges[0].unwrap(), 1.);
    near(r.basins[0].volume_bohr3, 8.);
}

#[test]
fn malformed_density_sites_grid_and_numeric_failures_leave_no_owners() {
    let ctx = Ctx::new();
    let (grid, sites) = fixture(16, 0.);
    for radius in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(run(&ctx, &density(1.), &grid, &sites, radius).is_err());
    }
    for bad in [
        vec![],
        vec![sites[0]; 129],
        vec![Site {
            reference_charge: f64::NAN,
            ..sites[0]
        }],
        vec![Site {
            reference_charge: -1.,
            ..sites[0]
        }],
        vec![Site {
            position: point([f64::NAN; 3]),
            ..sites[0]
        }],
    ] {
        assert!(run(&ctx, &density(1.), &grid, &bad, 1.).is_err());
    }
    let finite_grid = Grid::new(point([0.; 3]), grid.spacing(), grid.counts()).unwrap();
    assert!(run(&ctx, &density(1.), &finite_grid, &sites, 1.).is_err());
    for p in [
        density(-1.),
        density(0.),
        density(f64::NAN),
        Matrix::square(1),
    ] {
        assert!(run(&ctx, &p, &grid, &sites, 1.).is_err());
    }
    let mut bad = density(1.);
    bad.set(0, 1, Complex::real(0.));
    assert!(run(&ctx, &bad, &grid, &sites, 1.).is_err());
    // A positive total must not hide a negative beta-electron channel.
    assert!(
        periodic::run(
            &ctx,
            &Waves,
            Density::Collinear {
                alpha: &density(2.),
                beta: &density(-1.)
            },
            &grid,
            &sites,
            Length::bohr(1.),
            Convention::AllElectron
        )
        .is_err()
    );
    let mut huge = Matrix::square(1);
    huge.set(0, 0, 1e308);
    assert!(
        periodic::run(
            &ctx,
            &Constant,
            Density::Total(&huge),
            &grid,
            &sites,
            Length::bohr(10.),
            Convention::AllElectron
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_and_retained_memory_follow_the_public_quote() {
    let (grid, sites) = fixture(4096, 0.);
    let bytes = periodic::workspace_bytes::<Complex>(&grid, 2, 2).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, &density(1.), &grid, &sites, 0.8)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    let r = run(&ctx, &density(1.), &grid, &sites, 0.8).unwrap();
    assert!(ctx.memory().used() >= 2 << 20);
    assert!(ctx.memory().used() < bytes);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &density(1.), &grid, &sites, 0.8)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert!(periodic::workspace_bytes::<Complex>(&grid, usize::MAX, 2).is_err());
}

#[test]
fn entry_sampling_association_and_publication_cancellation_release_every_owner() {
    struct Cancel {
        ctx: Ctx,
        suffix: &'static str,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with(self.suffix) {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let (grid, sites) = fixture(32, 0.);
    for suffix in [
        "entry",
        "bader_periodic_sample",
        "bader_association",
        "bader_periodic_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            suffix,
        }));
        if suffix == "entry" {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            run(&live, &density(1.), &grid, &sites, 0.8)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn provider_failure_is_not_converted_to_partial_population() {
    struct Fails;
    impl Basis for Fails {
        type Value = f64;
        fn dimension(&self) -> usize {
            1
        }
        fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
            content_hash(&"failing", "test/1")
        }
        fn evaluate_point(
            &self,
            _: &Ctx,
            _: [Length; 3],
            _: &mut [f64],
            _: Option<&mut [f64]>,
        ) -> Result<()> {
            Err(QError::InvalidInput {
                field: "fixture".into(),
                message: "provider failed".into(),
            })
        }
    }
    let ctx = Ctx::new();
    let (grid, sites) = fixture(16, 0.);
    let p = Matrix::square(1);
    let err = periodic::run(
        &ctx,
        &Fails,
        Density::Total(&p),
        &grid,
        &sites,
        Length::bohr(1.),
        Convention::AllElectron,
    )
    .unwrap_err();
    assert!(err.to_string().contains("provider failed"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn site_images_and_repeated_runs_preserve_complete_result_bits() {
    let ctx = Ctx::new();
    let (grid, sites) = fixture(32, 0.);
    let p = density(1.);
    let fingerprint = |r: &periodic::Populations<'_>| {
        let values: Vec<_> = r
            .basins
            .iter()
            .flat_map(|b| {
                [
                    b.electrons.to_bits(),
                    b.volume_bohr3.to_bits(),
                    b.maximum.maximum_density.to_bits(),
                ]
            })
            .chain([
                r.electrons.to_bits(),
                r.cell_charge.to_bits(),
                r.partition_difference.to_bits(),
                r.volume_difference_bohr3.to_bits(),
            ])
            .chain(r.charges.iter().map(|v| v.unwrap().to_bits()))
            .collect();
        content_hash(
            &(values, format!("{:?}", r.association.basins)),
            "periodic-population-test/1",
        )
        .unwrap()
        .to_hex()
    };
    let expected = fingerprint(&run(&ctx, &p, &grid, &sites, 0.8).unwrap());
    for shift in [0., 2., -3.] {
        let moved = sites.map(|s| Site {
            position: point([s.position[0].as_bohr() + shift * TAU, shift, -shift]),
            ..s
        });
        assert_eq!(
            fingerprint(&run(&ctx, &p, &grid, &moved, 0.8).unwrap()),
            expected
        );
    }
    eprintln!("periodic population witness: {expected}");
}
