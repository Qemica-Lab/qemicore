//! Original analytic periodic fields; no imported chemistry or reference data.
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, Progress, ProgressSink},
    hash::{ContentHash, content_hash},
    units::Length,
};
use qemicore_props::bader::{
    Grid,
    periodic::{
        self, Convention, Density, Site,
        convergence::{self, Settings, Stop},
    },
};
use qemicore_tensor::{basis::Basis, complex::Complex, dense::Matrix};
use std::{
    f64::consts::{PI, TAU},
    sync::Arc,
};

struct Waves;
impl Basis for Waves {
    type Value = Complex;
    fn dimension(&self) -> usize {
        3
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"analytic periodic convergence waves", "test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        p: [Length; 3],
        out: &mut [Complex],
        _: Option<&mut [Complex]>,
    ) -> Result<()> {
        let (s, c) = p[0].as_bohr().sin_cos();
        out[0] = Complex::real(1. / TAU.sqrt());
        out[1] = Complex::new(c, s) * out[0];
        out[2] = out[1].conj();
        Ok(())
    }
}
fn density(constant: f64, scale: f64) -> Matrix<Complex> {
    let c = [
        Complex::real(constant),
        Complex::real(1.),
        Complex::new(0., 0.5),
    ];
    let mut p = Matrix::square(3);
    for (i, x) in c.iter().enumerate() {
        for (j, y) in c.iter().enumerate() {
            p.set(i, j, *x * y.conj() * Complex::real(scale));
        }
    }
    p
}
fn fixture() -> (Grid, [Site; 2], Settings) {
    let grid = Grid::periodic(
        [Length::bohr(0.); 3],
        [TAU / 16., 0.5, 0.5].map(Length::bohr),
        [16, 2, 2],
    )
    .unwrap();
    let sites = [PI / 4., 5. * PI / 4.].map(|x| Site {
        position: [x, 0., 0.].map(Length::bohr),
        reference_charge: 1.,
    });
    let settings = Settings {
        radius: Length::bohr(0.9),
        convention: Convention::ValenceOnly,
        population_tolerance: 1e-10,
        count_tolerance: 1e-10,
        volume_tolerance_bohr3: 1e-10,
        expected_electrons: 1.25,
        expected_spin: None,
        max_rounds: 2,
        consecutive_rounds: 2,
    };
    (grid, sites, settings)
}
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11, "{a} versus {b}");
}

#[test]
fn complete_phase_schedule_preserves_period_and_matches_independent_integrals() {
    let (grid, sites, settings) = fixture();
    let ctx = Ctx::new();
    let p = density(0., 1.);
    let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.history.len(), 2);
    assert_eq!(r.data.grid.counts(), [64, 8, 8]);
    assert_eq!(r.data.grid.point(0), grid.point(0));
    assert_eq!(r.data.convention, Convention::ValenceOnly);
    for (round, h) in r.history.iter().enumerate() {
        assert!(h.passed);
        for (i, s) in h.samples.iter().enumerate() {
            let factor = 1 << (round + usize::from(i >= 8));
            assert_eq!(s.counts, grid.counts().map(|n| n * factor));
            assert_eq!(s.phase_mask, (i + 1) % 8);
            assert_eq!(s.refined, i >= 8);
            near(s.electron_difference, 0.);
            near(s.partition_difference, 0.);
            assert_eq!(s.basins, 2);
            assert_eq!(s.unassigned_basins, 0);
            for a in 0..3 {
                near(
                    s.spacing[a].as_bohr() * s.counts[a] as f64,
                    grid.spacing()[a].as_bohr() * grid.counts()[a] as f64,
                );
                near(
                    s.origin[a].as_bohr(),
                    if s.phase_mask & (1 << a) != 0 {
                        s.spacing[a].as_bohr() / 2.
                    } else {
                        0.
                    },
                );
            }
            for q in &s.charges {
                near(q.unwrap(), 0.375);
            }
            for v in &s.volumes_bohr3 {
                near(v.unwrap(), PI);
            }
        }
    }
    for b in &r.data.basins {
        near(b.electrons, 0.625);
        near(b.volume_bohr3, PI);
    }
    assert!(ctx.memory().used() >= 1 << 20);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_history_sample_matches_a_separate_native_evaluation() {
    let (grid, sites, mut settings) = fixture();
    settings.max_rounds = 1;
    settings.consecutive_rounds = 1;
    settings.expected_electrons = 1.29;
    let ctx = Ctx::new();
    let p = density(0.2, 1.);
    let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(r.stop, Stop::RoundLimit);
    let h = &r.history[0];
    assert!(h.charge_range.unwrap() > 1e-5);
    assert!(h.volume_range_bohr3.unwrap() > 1e-5);
    assert!(
        h.samples[..7]
            .iter()
            .any(|s| (s.charges[0].unwrap() - h.samples[7].charges[0].unwrap()).abs() > 1e-5)
    );
    for s in &h.samples {
        let g = Grid::periodic(s.origin, s.spacing, s.counts).unwrap();
        let native = periodic::run(
            &ctx,
            &Waves,
            Density::Total(&p),
            &g,
            &sites,
            settings.radius,
            settings.convention,
        )
        .unwrap();
        assert_eq!(s.charges, native.charges);
        assert_eq!(
            s.partition_difference.to_bits(),
            native.partition_difference.to_bits()
        );
        assert_eq!(s.basins, native.basins.len());
        for (v, index) in s.volumes_bohr3.iter().zip(&native.association.site_basins) {
            assert_eq!(*v, index.map(|i| native.basins[i].volume_bohr3));
        }
    }
    let last = &h.samples[15];
    assert_eq!(r.data.grid.point(0).unwrap(), last.origin);
    assert_eq!(r.data.charges, last.charges);
    // A permissive charge tolerance must not bypass the independent volume gate.
    settings.population_tolerance = 100.;
    let volume_limited =
        convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(volume_limited.stop, Stop::RoundLimit);
    settings.volume_tolerance_bohr3 = 100.;
    let loose =
        convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(loose.stop, Stop::Converged);
}

#[test]
fn spin_integral_and_site_ranges_participate_without_core_reconstruction() {
    let (grid, mut sites, mut settings) = fixture();
    settings.expected_electrons = 1.5625;
    settings.expected_spin = Some(0.9375);
    settings.consecutive_rounds = 1;
    sites[0].reference_charge = 2.;
    sites[1].reference_charge = 3.;
    let p = density(0., 1.);
    let beta = density(0., 0.25);
    let ctx = Ctx::new();
    let r = convergence::run(
        &ctx,
        &Waves,
        Density::Collinear {
            alpha: &p,
            beta: &beta,
        },
        &grid,
        &sites,
        settings,
    )
    .unwrap();
    assert_eq!(r.stop, Stop::Converged);
    assert_eq!(r.history.len(), 1);
    near(r.data.electrons, 1.5625);
    near(r.data.spin.unwrap(), 0.9375);
    near(r.data.charges[0].unwrap(), 1.21875);
    near(r.data.charges[1].unwrap(), 2.21875);
    for s in &r.history[0].samples {
        near(s.spin_difference.unwrap(), 0.);
        near(s.spin_partition_difference.unwrap(), 0.);
        for spin in s.spins.as_ref().unwrap() {
            near(spin.unwrap(), 0.46875);
        }
    }
    settings.expected_spin = Some(0.9);
    let wrong = convergence::run(
        &ctx,
        &Waves,
        Density::Collinear {
            alpha: &p,
            beta: &beta,
        },
        &grid,
        &sites,
        settings,
    )
    .unwrap();
    assert_eq!(wrong.stop, Stop::RoundLimit);
    assert!(wrong.history.iter().all(|h| !h.passed));
}

#[test]
fn missing_assignments_and_wrong_expected_counts_never_claim_convergence() {
    let (grid, sites, mut settings) = fixture();
    let p = density(0., 1.);
    let ctx = Ctx::new();
    settings.radius = Length::bohr(0.01);
    let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(r.stop, Stop::RoundLimit);
    assert!(
        r.history
            .iter()
            .all(|h| !h.passed && h.charge_range.is_none())
    );
    assert!(
        r.history
            .iter()
            .flat_map(|h| &h.samples)
            .any(|s| s.unassigned_basins > 0)
    );
    settings.radius = Length::bohr(0.9);
    settings.expected_electrons = 1.3;
    let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert_eq!(r.stop, Stop::RoundLimit);
    assert!(r.history.iter().all(|h| !h.passed));
}

#[test]
fn malformed_controls_spin_policy_and_first_grid_limits_are_errors() {
    let (grid, sites, settings) = fixture();
    let p = density(0., 1.);
    let ctx = Ctx::new();
    for bad in [
        Settings {
            population_tolerance: 0.,
            ..settings
        },
        Settings {
            count_tolerance: f64::NAN,
            ..settings
        },
        Settings {
            volume_tolerance_bohr3: -1.,
            ..settings
        },
        Settings {
            radius: Length::bohr(0.),
            ..settings
        },
        Settings {
            expected_electrons: 0.,
            ..settings
        },
        Settings {
            expected_spin: Some(2.),
            ..settings
        },
        Settings {
            max_rounds: 9,
            ..settings
        },
        Settings {
            max_rounds: 0,
            ..settings
        },
        Settings {
            consecutive_rounds: 0,
            ..settings
        },
        Settings {
            consecutive_rounds: 3,
            ..settings
        },
    ] {
        assert!(convergence::workspace_bytes::<Complex>(&grid, 3, 2, bad).is_err());
        assert!(convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, bad).is_err());
    }
    assert!(
        convergence::run(
            &ctx,
            &Waves,
            Density::Total(&p),
            &grid,
            &sites,
            Settings {
                expected_spin: Some(0.),
                ..settings
            }
        )
        .is_err()
    );
    assert!(
        convergence::run(
            &ctx,
            &Waves,
            Density::Collinear {
                alpha: &p,
                beta: &p
            },
            &grid,
            &sites,
            settings
        )
        .is_err()
    );
    let finite = Grid::new([Length::bohr(0.); 3], grid.spacing(), grid.counts()).unwrap();
    let huge = Grid::periodic([Length::bohr(0.); 3], [Length::bohr(1.); 3], [128; 3]).unwrap();
    for g in [&finite, &huge] {
        assert!(convergence::workspace_bytes::<Complex>(g, 3, 2, settings).is_err());
    }
    for n in [0, 129] {
        assert!(convergence::workspace_bytes::<Complex>(&grid, 3, n, settings).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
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

struct ProductField;
impl Basis for ProductField {
    type Value = f64;
    fn dimension(&self) -> usize {
        1
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"three-axis analytic periodic product", "test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        p: [Length; 3],
        out: &mut [f64],
        _: Option<&mut [f64]>,
    ) -> Result<()> {
        out[0] = p
            .into_iter()
            .map(|x| 2. + (2. * TAU * x.as_bohr()).cos())
            .product::<f64>()
            .sqrt();
        Ok(())
    }
}

#[test]
fn three_dimensional_eight_basin_field_tests_every_shift_axis() {
    let (_, _, mut settings) = fixture();
    settings.max_rounds = 1;
    settings.consecutive_rounds = 1;
    settings.expected_electrons = 8.;
    settings.radius = Length::bohr(0.3);
    let grid = Grid::periodic([Length::bohr(0.); 3], [Length::bohr(0.125); 3], [8; 3]).unwrap();
    let sites: Vec<_> = (0..8)
        .map(|mask| Site {
            position: std::array::from_fn(|a| {
                Length::bohr(if mask & (1 << a) == 0 { 0. } else { 0.5 })
            }),
            reference_charge: 2.,
        })
        .collect();
    let p = Matrix::from_col_major(1, 1, vec![1.]).unwrap();
    let ctx = Ctx::new();
    let r = convergence::run(
        &ctx,
        &ProductField,
        Density::Total(&p),
        &grid,
        &sites,
        settings,
    )
    .unwrap();
    assert_eq!(r.stop, Stop::Converged);
    for s in &r.history[0].samples {
        assert_eq!(s.basins, 8);
        assert_eq!(s.unassigned_basins, 0);
        near(s.electron_difference, 0.);
        for q in &s.charges {
            near(q.unwrap(), 1.);
        }
        for v in &s.volumes_bohr3 {
            near(v.unwrap(), 0.125);
        }
    }
}

#[test]
fn later_coordinate_domain_limit_keeps_complete_history_and_nonconverged_stop() {
    let (_, _, mut settings) = fixture();
    settings.max_rounds = 8;
    settings.consecutive_rounds = 8;
    settings.expected_electrons = 1.;
    settings.radius = Length::bohr(1000.);
    let origin = [2_f64.powi(52), 0., 0.].map(Length::bohr);
    let grid = Grid::periodic(origin, [Length::bohr(16.); 3], [2; 3]).unwrap();
    let sites = [Site {
        position: origin,
        reference_charge: 1.,
    }];
    let density = Matrix::from_col_major(1, 1, vec![1.]).unwrap();
    let ctx = Ctx::new();
    let r = convergence::run(
        &ctx,
        &Constant,
        Density::Total(&density),
        &grid,
        &sites,
        settings,
    )
    .unwrap();
    assert!(matches!(r.stop, Stop::GridLimit(_)));
    assert!(!r.history.is_empty() && r.history.len() < 8);
    assert!(r.history.iter().all(|h| !h.passed));
    assert_eq!(
        r.data.grid.counts(),
        r.history.last().unwrap().samples[15].counts
    );
    near(r.data.electrons, 32_f64.powi(3));
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn peak_and_retained_storage_honor_exact_short_occupied_and_cancelled_admission() {
    let (grid, sites, settings) = fixture();
    let p = density(0., 1.);
    let bytes = convergence::workspace_bytes::<Complex>(&grid, 3, 2, settings).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).unwrap();
    assert!(ctx.memory().used() >= 1 << 20 && ctx.memory().used() < bytes);
    assert_eq!(
        convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        convergence::run(&short, &Waves, Density::Total(&p), &grid, &sites, settings)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for stage in [
        "entry",
        "bader_periodic_sample",
        "periodic_convergence_sample",
        "periodic_convergence_round",
        "periodic_convergence_publish",
    ] {
        let ctx = Ctx::new().with_memory_limit(bytes);
        let work = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            convergence::run(&work, &Waves, Density::Total(&p), &grid, &sites, settings)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Broken;
impl Basis for Broken {
    type Value = Complex;
    fn dimension(&self) -> usize {
        3
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        Waves.content_hash(ctx)
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        _: [Length; 3],
        _: &mut [Complex],
        _: Option<&mut [Complex]>,
    ) -> Result<()> {
        Err(QError::InvalidInput {
            field: "test provider".into(),
            message: "deliberate failure".into(),
        })
    }
}

struct LateFailure(std::sync::atomic::AtomicUsize, usize);
impl Basis for LateFailure {
    type Value = Complex;
    fn dimension(&self) -> usize {
        3
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        Waves.content_hash(ctx)
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        out: &mut [Complex],
        g: Option<&mut [Complex]>,
    ) -> Result<()> {
        if self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= self.1 {
            return Broken.evaluate_point(ctx, p, out, g);
        }
        Waves.evaluate_point(ctx, p, out, g)
    }
}

#[test]
fn density_and_provider_failures_do_not_return_partial_histories() {
    let (grid, sites, settings) = fixture();
    let ctx = Ctx::new();
    for scale in [0., -1., f64::NAN] {
        let p = density(0., scale);
        assert!(
            convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let p = density(0., 1.);
    assert!(convergence::run(&ctx, &Broken, Density::Total(&p), &grid, &sites, settings).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let limit = 8 * grid.len() * (1 + 8);
    let late = LateFailure(std::sync::atomic::AtomicUsize::new(0), limit);
    assert!(convergence::run(&ctx, &late, Density::Total(&p), &grid, &sites, settings).is_err());
    assert!(late.0.load(std::sync::atomic::Ordering::Relaxed) > limit);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn repeated_full_history_and_final_populations_have_a_stable_worker_witness() {
    let (grid, sites, settings) = fixture();
    let p = density(0., 1.);
    let mut expected = None;
    // Run this executable under 1/2/8 worker environments and compare its witness.
    for _ in 0..3 {
        let evidence = {
            let ctx = Ctx::new();
            let r = convergence::run(&ctx, &Waves, Density::Total(&p), &grid, &sites, settings)
                .unwrap();
            let d = &r.data;
            let a = &d.association;
            format!(
                "{:?}",
                (
                    (r.method, r.settings, &r.stop, &r.history),
                    (
                        &d.grid,
                        d.convention,
                        &d.sites,
                        &d.basins,
                        &d.charges,
                        &d.spins
                    ),
                    (
                        &a.sites,
                        a.radius,
                        a.cell_lengths,
                        &a.basins,
                        &a.site_basins
                    ),
                    (
                        d.electrons,
                        d.spin,
                        d.cell_charge,
                        d.unassigned_electrons,
                        d.partition_difference,
                        d.volume_difference_bohr3,
                        d.spin_partition_difference
                    ),
                )
            )
        };
        if let Some(previous) = &expected {
            assert_eq!(&evidence, previous);
        } else {
            expected = Some(evidence);
        }
    }
    eprintln!(
        "periodic convergence witness: {}",
        content_hash(&expected, "test/1").unwrap()
    );
}
