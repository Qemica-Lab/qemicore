//! Independent field identities across real Gaussians and complex plane waves.
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_mol::{Point, io::xyz};
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_props::field;
use qemicore_tensor::{
    basis::{self, Basis, SampleScalar},
    complex::Complex,
    dense::Matrix,
    dual::Dual,
};

struct Fixed<S: SampleScalar>(Vec<S>);
impl<S: SampleScalar> Basis for Fixed<S> {
    type Value = S;
    fn dimension(&self) -> usize {
        self.0.len()
    }
    fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"field fixture", "test/1")
    }
    fn evaluate_point(
        &self,
        _: &Ctx,
        _: [Length; 3],
        values: &mut [S],
        _: Option<&mut [S]>,
    ) -> Result<()> {
        values.copy_from_slice(&self.0);
        Ok(())
    }
}

fn outer(c: &[Complex]) -> Matrix<Complex> {
    let mut p = Matrix::square(c.len());
    for mu in 0..c.len() {
        for nu in 0..c.len() {
            p.set(mu, nu, c[mu] * c[nu].conj());
        }
    }
    p
}

#[test]
fn gaussian_fields_preserve_legacy_cube_contraction_bits() {
    let ctx = Ctx::new();
    let mol = xyz::parse("3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).unwrap();
    let shells = BasisSet::build("cc-pVTZ", &mol).unwrap();
    let gaussian = Gaussian::new(&ctx, &shells).unwrap();
    let n = gaussian.dimension();
    let c: Vec<_> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
    let mut p = Matrix::square(n);
    for mu in 0..n {
        for nu in 0..n {
            p.set(mu, nu, c[mu] * c[nu]);
        }
    }
    let points: Vec<_> = (0..517)
        .map(|i| Point::bohr(f64::from(i) * 0.003, 0.21, -0.17))
        .collect();
    let samples = basis::evaluate(&ctx, &gaussian, &points, false).unwrap();
    let mut expected_rho = Vec::new();
    let mut expected_psi = Vec::new();
    for k in 0..points.len() {
        let row = samples.row(k);
        let mut rho = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                rho += p.get(mu, nu) * row[mu] * row[nu];
            }
        }
        expected_rho.push(rho);
        expected_psi.push(c.iter().zip(row).map(|(c, phi)| c * phi).sum::<f64>());
    }
    let erased: &dyn Basis<Value = f64> = &gaussian;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut rho = vec![0.; points.len()];
            let mut psi = rho.clone();
            field::density_into(&ctx, erased, &p, &points, &mut rho).unwrap();
            field::orbital_into(&ctx, erased, &c, &points, &mut psi).unwrap();
            assert_eq!(
                rho.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_rho.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                psi.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_psi.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        });
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complex_plane_wave_density_uses_the_coefficient_not_bra_convention() {
    let ctx = Ctx::new();
    let side = std::f64::consts::TAU;
    let lattice =
        Lattice::new([[side, 0., 0.], [0., side, 0.], [0., 0., side]].map(|v| v.map(Length::bohr)))
            .unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(0.6)).unwrap();
    let mut c = vec![Complex::ZERO; waves.dimension()];
    c[0] = Complex::real(1. / 2_f64.sqrt());
    let mode = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    c[mode] = Complex::new(0., 1. / 2_f64.sqrt());
    let density = outer(&c);
    let points: Vec<_> = (0..517)
        .map(|i| {
            [
                Length::bohr(f64::from(i) * side / 516.),
                Length::bohr(0.),
                Length::bohr(0.),
            ]
        })
        .collect();
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut rho = vec![0.; points.len()];
                let mut psi = vec![Complex::ZERO; points.len()];
                let erased: &dyn Basis<Value = Complex> = &waves;
                field::density_into(&ctx, erased, &density, &points, &mut rho).unwrap();
                field::orbital_into(&ctx, erased, &c, &points, &mut psi).unwrap();
                for ((r, z), p) in rho.iter().zip(&psi).zip(&points) {
                    let expected = (1. - p[0].as_bohr().sin()) / waves.volume_bohr3();
                    assert!((r - expected).abs() < 1e-15);
                    assert!((r - z.norm_sqr()).abs() < 1e-15);
                    let (sin, cos) = p[0].as_bohr().sin_cos();
                    let normalization = (2. * waves.volume_bohr3()).sqrt();
                    assert!((z.re - (1. - sin) / normalization).abs() < 1e-15);
                    assert!((z.im - cos / normalization).abs() < 1e-15);
                }
                // At pi/2, the wrong phi† P phi convention gives 2/V, not zero.
                assert!(rho[129].abs() < 1e-15);
                assert!(psi[0].im.abs() > 1e-3);
                let bits: Vec<_> = rho
                    .iter()
                    .map(|v| v.to_bits())
                    .chain(psi.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]))
                    .collect();
                if let Some(expected) = &baseline {
                    assert_eq!(&bits, expected);
                } else {
                    baseline = Some(bits);
                }
            });
    }
    let rotated: Vec<_> = c.iter().map(|&z| Complex::I * z).collect();
    let mut rho = vec![0.; points.len()];
    field::density_into(&ctx, &waves, &outer(&rotated), &points, &mut rho).unwrap();
    for (r, p) in rho.iter().zip(&points) {
        assert!((r - (1. - p[0].as_bohr().sin()) / waves.volume_bohr3()).abs() < 1e-15);
    }
    let grid = waves.grid();
    let quadrature: Vec<_> = (0..grid.point_count())
        .map(|i| lattice.cartesian(grid.fractional(i).unwrap()).unwrap())
        .collect();
    let mut values = vec![0.; quadrature.len()];
    field::density_into(&ctx, &waves, &density, &quadrature, &mut values).unwrap();
    assert!(
        (values.iter().sum::<f64>() * waves.volume_bohr3() / values.len() as f64 - 1.).abs()
            < 1e-12
    );
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(waves);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_complex_density_composes_with_periodic_basins_without_an_electronic_engine() {
    use qemicore_props::bader::{self, Grid, Partition};

    let ctx = Ctx::new();
    let side = std::f64::consts::TAU;
    let lattice =
        Lattice::new([[side, 0., 0.], [0., side, 0.], [0., 0., side]].map(|v| v.map(Length::bohr)))
            .unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(0.6)).unwrap();
    let mut coefficients = vec![Complex::ZERO; waves.dimension()];
    for (mode, coefficient) in [
        ([1, 0, 0], Complex::ONE),
        ([-1, 0, 0], Complex::new(0., 0.5)),
    ] {
        coefficients[waves.modes().iter().position(|m| *m == mode).unwrap()] = coefficient;
    }
    let density = outer(&coefficients);
    // psi = (exp(ix) + i exp(-ix)/2)/sqrt(V), hence
    // rho = (5/4 + sin(2x))/V. Its two equal basins each contain 5/8.
    let volume = side.powi(3);
    let trace: f64 = (0..density.rows()).map(|i| density.get(i, i).re).sum();
    assert_eq!(trace.to_bits(), 1.25_f64.to_bits());
    for nx in [16, 32] {
        for shift in [0., 3.] {
            let h = [side / nx as f64, side / 3., side / 4.];
            let grid = Grid::periodic(
                [
                    Length::bohr(shift * h[0]),
                    Length::bohr(0.),
                    Length::bohr(0.),
                ],
                h.map(Length::bohr),
                [nx, 3, 4],
            )
            .unwrap();
            let points: Vec<_> = (0..grid.len()).map(|i| grid.point(i).unwrap()).collect();
            let mut expected_bits = None;
            for workers in [1, 2, 8] {
                let bits = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| {
                        let mut rho = vec![0.; grid.len()];
                        field::density_into(&ctx, &waves, &density, &points, &mut rho).unwrap();
                        for (&value, point) in rho.iter().zip(&points) {
                            let expected = (1.25 + (2. * point[0].as_bohr()).sin()) / volume;
                            assert!((value - expected).abs() < 1e-14);
                        }
                        assert_eq!(ctx.memory().used(), 1 << 20);
                        let partition = Partition::new(&ctx, &grid, &rho).unwrap();
                        assert_eq!(partition.method(), bader::PERIODIC_METHOD);
                        assert_eq!(partition.basins().len(), 2);
                        let mut populations = vec![0.; 2];
                        let mut volumes = vec![0.; 2];
                        partition
                            .integrate_into(&ctx, &rho, &mut populations)
                            .unwrap();
                        partition
                            .integrate_into(&ctx, &vec![1.; grid.len()], &mut volumes)
                            .unwrap();
                        for ((basin, population), basin_volume) in
                            partition.basins().iter().zip(&populations).zip(&volumes)
                        {
                            assert!(!basin.boundary_maximum);
                            assert!((population - 0.625).abs() < 1e-11);
                            assert!((basin_volume - volume * 0.5).abs() < 1e-10);
                            let peak = points[basin.representative][0].as_bohr();
                            assert!(((2. * peak).sin() - 1.).abs() < 1e-14);
                        }
                        let sampled = rho.iter().sum::<f64>() * grid.cell_volume();
                        assert!((sampled - trace).abs() < 1e-12);
                        assert!((populations.iter().sum::<f64>() - sampled).abs() < 1e-12);
                        rho.iter()
                            .chain(&populations)
                            .chain(&volumes)
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    });
                assert_eq!(ctx.memory().used(), 1 << 20);
                if let Some(expected) = &expected_bits {
                    assert_eq!(&bits, expected);
                } else {
                    expected_bits = Some(bits);
                }
            }
        }
    }
    drop(waves);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn periodic_site_populations_consume_native_plane_waves_with_retained_ownership() {
    use qemicore_props::bader::{
        Grid,
        periodic::{self, Convention, Density, Site},
    };
    let ctx = Ctx::new();
    let side = std::f64::consts::TAU;
    let lattice =
        Lattice::new([[side, 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|p| p.map(Length::bohr)))
            .unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(0.6)).unwrap();
    let mut c = vec![Complex::ZERO; waves.dimension()];
    for (mode, value) in [
        ([1, 0, 0], Complex::ONE),
        ([-1, 0, 0], Complex::new(0., 0.5)),
    ] {
        c[waves.modes().iter().position(|m| *m == mode).unwrap()] = value;
    }
    let density = outer(&c);
    let sites = [side / 8., 5. * side / 8.].map(|x| Site {
        position: [x, 0., 0.].map(Length::bohr),
        reference_charge: 1.,
    });
    for nx in [16, 32] {
        let grid = Grid::periodic(
            [Length::bohr(0.); 3],
            [side / nx as f64, 0.25, 0.25].map(Length::bohr),
            [nx, 4, 4],
        )
        .unwrap();
        let mut expected = None;
        for workers in [1, 2, 8] {
            let bits = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let result = periodic::run(
                        &ctx,
                        &waves,
                        Density::Total(&density),
                        &grid,
                        &sites,
                        Length::bohr(0.8),
                        Convention::ValenceOnly,
                    )
                    .unwrap();
                    assert!(ctx.memory().used() > 1 << 20);
                    assert!((result.electrons - 1.25).abs() < 1e-12);
                    assert!((result.cell_charge - 0.75).abs() < 1e-12);
                    assert!(result.unassigned_electrons.abs() < 1e-12);
                    for b in &result.basins {
                        assert!((b.electrons - 0.625).abs() < 1e-12);
                        assert!((b.volume_bohr3 - side * 0.5).abs() < 1e-12);
                    }
                    for q in &result.charges {
                        assert!((q.unwrap() - 0.375).abs() < 1e-12);
                    }
                    result
                        .basins
                        .iter()
                        .flat_map(|b| [b.electrons.to_bits(), b.volume_bohr3.to_bits()])
                        .chain(result.charges.iter().map(|q| q.unwrap().to_bits()))
                        .chain([
                            result.electrons.to_bits(),
                            result.partition_difference.to_bits(),
                            result.volume_difference_bohr3.to_bits(),
                        ])
                        .collect::<Vec<_>>()
                });
            assert_eq!(ctx.memory().used(), 1 << 20);
            if let Some(previous) = &expected {
                assert_eq!(&bits, previous);
            } else {
                expected = Some(bits);
            }
        }
    }
    drop(waves);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn dual_field_channels_match_analytic_derivatives_and_real_value_bits() {
    let ctx = Ctx::new();
    let b = Fixed(vec![Dual::variable(2.), Dual::constant(-0.3)]);
    let c = [Dual::constant(0.7), Dual::constant(-0.2)];
    let p = Matrix::from_col_major(2, 2, [1., 0., 0., 1.].map(Dual::constant).to_vec()).unwrap();
    let points = [[Length::bohr(0.); 3]];
    let mut psi = [Dual {
        value: 0.,
        derivative: 0.,
    }];
    let mut rho = psi;
    field::orbital_into(&ctx, &b, &c, &points, &mut psi).unwrap();
    field::density_into(&ctx, &b, &p, &points, &mut rho).unwrap();
    assert!((psi[0].derivative - 0.7).abs() < 1e-15);
    assert!((rho[0].derivative - 4.).abs() < 1e-15);
    let mut ordinary = [0.];
    field::orbital_into(
        &ctx,
        &Fixed(vec![2., -0.3]),
        &[0.7, -0.2],
        &points,
        &mut ordinary,
    )
    .unwrap();
    assert_eq!(ordinary[0].to_bits(), psi[0].value.to_bits());
    field::density_into(
        &ctx,
        &Fixed(vec![2., -0.3]),
        &Matrix::identity(2),
        &points,
        &mut ordinary,
    )
    .unwrap();
    assert_eq!(ordinary[0].to_bits(), rho[0].value.to_bits());
    let mut plus = [0.];
    let mut minus = [0.];
    field::density_into(
        &ctx,
        &Fixed(vec![2. + 1e-5, -0.3]),
        &Matrix::identity(2),
        &points,
        &mut plus,
    )
    .unwrap();
    field::density_into(
        &ctx,
        &Fixed(vec![2. - 1e-5, -0.3]),
        &Matrix::identity(2),
        &points,
        &mut minus,
    )
    .unwrap();
    assert!((rho[0].derivative - (plus[0] - minus[0]) / 2e-5).abs() < 1e-9);
    let bad = Fixed(vec![Dual {
        value: 1.,
        derivative: f64::NAN,
    }]);
    assert_eq!(
        field::orbital_into(&ctx, &bad, &c[..1], &points, &mut psi)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn input_refusals_precede_writes_and_scratch_is_released() {
    let basis = Fixed(vec![1., 2.]);
    let points = [[Length::bohr(0.); 3]; 2];
    let bytes = field::workspace_bytes::<f64>(2).unwrap();
    assert_eq!(bytes, 1 << 20);
    assert_eq!(bytes, field::workspace_bytes::<Complex>(2).unwrap());
    assert!(field::workspace_bytes::<f64>(0).is_err());
    assert!(field::workspace_bytes::<f64>(usize::MAX).is_err());
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    let mut out = [99.; 2];
    assert_eq!(
        field::orbital_into(&ctx, &basis, &[1., 1.], &points, &mut out)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(out.map(f64::to_bits), [99_f64.to_bits(); 2]);
    let ctx = Ctx::new().with_memory_limit(bytes);
    field::orbital_into(&ctx, &basis, &[1., 1.], &points, &mut out).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    for c in [&[1.][..], &[1., f64::NAN][..]] {
        assert_eq!(
            field::orbital_into(&ctx, &basis, c, &points, &mut out)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut p = Matrix::identity(2);
    p.set(0, 1, 0.1);
    assert_eq!(
        field::density_into(&ctx, &basis, &p, &points, &mut out)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut complex = Matrix::square(1);
    complex.set(0, 0, Complex::I);
    assert_eq!(
        field::density_into(
            &ctx,
            &Fixed(vec![Complex::ONE]),
            &complex,
            &points,
            &mut out
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    out.fill(99.);
    let mut bad = points;
    bad[1][0] = Length::bohr(f64::NAN);
    assert_eq!(
        field::orbital_into(&ctx, &basis, &[1., 1.], &bad, &mut out)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(out.map(f64::to_bits), [99_f64.to_bits(); 2]);
    assert_eq!(
        field::orbital_into(&ctx, &basis, &[1., 1.], &points, &mut out[..1])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        field::orbital_into(&ctx, &Fixed(vec![f64::MAX]), &[2.], &points, &mut out)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        field::orbital_into(&ctx, &basis, &[1., 1.], &points, &mut out)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let empty = Ctx::new().with_memory_limit(0);
    field::orbital_into(&empty, &basis, &[1., 1.], &[] as &[[Length; 3]], &mut []).unwrap();
}

#[test]
fn serial_contraction_keeps_signed_zero_and_does_not_switch_at_a_tile_boundary() {
    let ctx = Ctx::new();
    let basis = Fixed(vec![1.; 2051]);
    let mut c = vec![-0.; 2051];
    let point = [[Length::bohr(0.); 3]];
    let mut out = [0.];
    field::orbital_into(&ctx, &basis, &c, &point, &mut out).unwrap();
    assert_eq!(out[0].to_bits(), (-0_f64).to_bits());
    c[0] = 1e16;
    c[1024] = -1e16;
    c[2050] = 3.;
    let expected = c.iter().sum::<f64>();
    field::orbital_into(&ctx, &basis, &c, &point, &mut out).unwrap();
    assert_eq!(out[0].to_bits(), expected.to_bits());
    let mut visited = 0;
    let result = qemicore_tensor::reduce::try_sum_in_order(
        0_f64,
        (0..5).map(|i| {
            visited += 1;
            if i == 2 {
                Err("stop")
            } else {
                Ok(f64::from(i))
            }
        }),
    );
    assert_eq!(result, Err("stop"));
    assert_eq!(visited, 3);
}

#[test]
fn mid_sampling_cancellation_releases_observed_scratch_and_marks_partial_output() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Cancelling {
        calls: AtomicUsize,
    }
    impl Basis for Cancelling {
        type Value = f64;
        fn dimension(&self) -> usize {
            1
        }
        fn content_hash(&self, _: &Ctx) -> Result<ContentHash> {
            content_hash(&"cancelling", "test/1")
        }
        fn evaluate_point(
            &self,
            ctx: &Ctx,
            _: [Length; 3],
            out: &mut [f64],
            _: Option<&mut [f64]>,
        ) -> Result<()> {
            assert_eq!(
                ctx.memory().used(),
                field::workspace_bytes::<f64>(1).unwrap()
            );
            if self.calls.fetch_add(1, Ordering::SeqCst) == 1 {
                ctx.cancel_token().cancel();
            }
            out[0] = 2.;
            Ok(())
        }
    }
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let b = Cancelling {
        calls: AtomicUsize::new(0),
    };
    let points = [[Length::bohr(0.); 3]; 3];
    let mut out = [99.; 3];
    assert_eq!(
        field::orbital_into(&ctx, &b, &[3.], &points, &mut out)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(b.calls.load(Ordering::SeqCst), 2);
    assert_eq!(out.map(f64::to_bits), [6_f64, 99., 99.].map(f64::to_bits));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn multi_mebibyte_scratch_class_is_admitted_exactly_and_released() {
    let n = 1 << 17;
    let bytes = field::workspace_bytes::<f64>(n).unwrap();
    assert_eq!(bytes, 2 << 20);
    let b = Fixed(vec![1.; n]);
    let coefficients = vec![1.; n];
    let points = [[Length::bohr(0.); 3]];
    let mut out = [0.];
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        field::orbital_into(&short, &b, &coefficients, &points, &mut out)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    field::orbital_into(&exact, &b, &coefficients, &points, &mut out).unwrap();
    assert_eq!(out[0].to_bits(), (n as f64).to_bits());
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn native_plane_wave_periodic_convergence_keeps_all_phase_history_at_each_worker_count() {
    use qemicore_props::bader::{
        Grid,
        periodic::{
            Convention, Density, Site,
            convergence::{self, Settings, Stop},
        },
    };
    let ctx = Ctx::new();
    let side = std::f64::consts::TAU;
    let lattice =
        Lattice::new([[side, 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|p| p.map(Length::bohr)))
            .unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(0.6)).unwrap();
    let mut coefficients = vec![Complex::ZERO; waves.dimension()];
    for (mode, value) in [
        ([1, 0, 0], Complex::ONE),
        ([-1, 0, 0], Complex::new(0., 0.5)),
    ] {
        coefficients[waves.modes().iter().position(|m| *m == mode).unwrap()] = value;
    }
    let density = outer(&coefficients);
    let sites = [side / 8., 5. * side / 8.].map(|x| Site {
        position: [x, 0., 0.].map(Length::bohr),
        reference_charge: 1.,
    });
    let grid = Grid::periodic(
        [Length::bohr(0.); 3],
        [side / 16., 0.5, 0.5].map(Length::bohr),
        [16, 2, 2],
    )
    .unwrap();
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
    let budget =
        convergence::workspace_bytes::<Complex>(&grid, waves.dimension(), sites.len(), settings)
            .unwrap();
    let mut previous = None;
    for workers in [1, 2, 8] {
        let history = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let admitted = ctx.reserve_memory(budget).unwrap();
                let result = convergence::run(
                    &admitted,
                    &waves,
                    Density::Total(&density),
                    &grid,
                    &sites,
                    settings,
                )
                .unwrap();
                assert_eq!(result.stop, Stop::Converged);
                assert_eq!(result.history.len(), 2);
                assert_eq!(result.data.grid.counts(), [64, 8, 8]);
                assert!((result.data.electrons - 1.25).abs() < 1e-12);
                for round in &result.history {
                    assert!(round.passed);
                    for sample in &round.samples {
                        assert_eq!(sample.basins, 2);
                        assert_eq!(sample.unassigned_basins, 0);
                        for charge in &sample.charges {
                            assert!((charge.unwrap() - 0.375).abs() < 1e-12);
                        }
                        for volume in &sample.volumes_bohr3 {
                            assert!((volume.unwrap() - side / 2.).abs() < 1e-12);
                        }
                    }
                }
                format!("{:?}", result.history)
            });
        assert_eq!(ctx.memory().used(), 1 << 20);
        if let Some(p) = &previous {
            assert_eq!(&history, p);
        } else {
            previous = Some(history);
        }
    }
    drop(waves);
    assert_eq!(ctx.memory().used(), 0);
}
