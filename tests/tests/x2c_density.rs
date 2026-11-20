//! Original analytic and native-operator checks; no external chemistry oracle.
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::ContentHash,
    units::{Length, SPEED_OF_LIGHT_AU},
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_ints::{
    Axis,
    relativistic::x2c::{self, picture_change},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::{
    bader::{Grid, Partition},
    expectation, field,
    x2c::density::{Density, WORKSPACE_BYTES},
};
use qemicore_tensor::{
    basis::Basis, dense::Matrix, quadrature::gauss_legendre_on, workspace::Reservation,
};

fn system(transform: impl Fn([f64; 3]) -> [f64; 3]) -> (Molecule, BasisSet) {
    let atoms = [("He", [-0.3, 0.1, -0.8]), ("H", [0.2, -0.2, 0.7])]
        .into_iter()
        .map(|(name, r)| {
            let [x, y, z] = transform(r);
            Atom::new(name, Point::bohr(x, y, z)).unwrap()
        })
        .collect();
    let mol = Molecule::new(atoms, 2, 2).unwrap();
    let basis = BasisSet {
        name: "original two-centre density fixture".into(),
        shells: vec![
            Shell::new(0, vec![1.1, 0.5], &[0.7, 0.3], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.7], &[1.], mol.atoms[1].position, 1).unwrap(),
        ],
    };
    (mol, basis)
}
fn supplied(h: &x2c::MolecularHamiltonian<'_>) -> Matrix<f64> {
    let mut p = Matrix::from_col_major(2, 2, vec![0.7, 0.1, 0.1, 0.3]).unwrap();
    let norm = expectation::density_matrix(&Ctx::new(), &p, &h.overlap).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            p.set(i, j, p.get(i, j) / norm);
        }
    }
    p
}
fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() < tolerance,
        "{a:.16e} != {b:.16e}; difference {:.3e}",
        (a - b).abs()
    );
}
fn samples<B: Basis<Value = f64> + ?Sized>(
    ctx: &Ctx,
    sampler: &Density<'_, B>,
    points: &[[Length; 3]],
) -> Vec<f64> {
    let mut out = vec![0.; points.len()];
    sampler.density_into(ctx, points, &mut out).unwrap();
    out
}

#[test]
fn scalar_gaussian_closed_form_has_separate_large_and_three_small_channels() {
    let ctx = Ctx::new();
    let centre = [0.2, -0.3, 0.4];
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(centre[0], centre[1], centre[2])).unwrap()],
        0,
        1,
    )
    .unwrap();
    let alpha = 1.3;
    let basis = BasisSet {
        name: "original normalized Gaussian".into(),
        shells: vec![Shell::new(0, vec![alpha], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
    let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
    let sampler = Density::new(&ctx, &h, &gaussian, &p).unwrap();
    let points =
        [[0.2, -0.3, 0.4], [0.6, 0.5, -0.7], [-1.1, -0.9, 0.8]].map(|p| p.map(Length::bohr));
    let got = samples(&ctx, &sampler, &points);
    for (point, actual) in points.iter().zip(got) {
        let r2 = (0..3)
            .map(|d| (point[d].as_bohr() - centre[d]).powi(2))
            .sum::<f64>();
        let phi2 = (2. * alpha / std::f64::consts::PI).powf(1.5) * (-2. * alpha * r2).exp();
        let large = 2. * h.large_component.get(0, 0).powi(2) * phi2;
        let small = 2. * h.small_component.get(0, 0).powi(2) * alpha.powi(2) * r2 * phi2
            / SPEED_OF_LIGHT_AU.powi(2);
        near(actual, large + small, 3e-15);
        if r2 > 0. {
            assert!(small > 1e-8);
            assert!(actual > large);
        }
    }
    near(sampler.electron_count(), 2., 2e-14);
}

#[test]
fn spatial_integrals_match_metric_and_all_first_and_second_moments() {
    let ctx = Ctx::new();
    let (mol, basis) = system(|r| r);
    let origin = Point::bohr(0.3, -0.1, 0.2);
    for finite in [false, true] {
        let nuclei =
            x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.02), Length::bohr(0.03)]).unwrap();
        let h = if finite {
            x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei)
        } else {
            x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis)
        }
        .unwrap();
        let p = supplied(&h);
        let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
        let sampler = Density::new(&ctx, &h, &gaussian, &p).unwrap();
        // Tensor-product quadrature is independent of the Hermite integral
        // recurrence and operator transformation. Predetermined 64 nodes/axis,
        // box [-8,8], 3e-10 tolerance for count and all ten moments.
        let (nodes, weights) = gauss_legendre_on(64, -8., 8.);
        let mut integrals = [0.; 10];
        for (ix, &x) in nodes.iter().enumerate() {
            for (iy, &y) in nodes.iter().enumerate() {
                let points: Vec<_> = nodes.iter().map(|&z| [x, y, z].map(Length::bohr)).collect();
                let rho = samples(&ctx, &sampler, &points);
                for (iz, &z) in nodes.iter().enumerate() {
                    let [a, b, c] = [x - origin.x, y - origin.y, z - origin.z];
                    let monomials = [1., a, b, c, a * a, a * b, a * c, b * b, b * c, c * c];
                    let w = weights[ix] * weights[iy] * weights[iz] * rho[iz];
                    for (sum, f) in integrals.iter_mut().zip(monomials) {
                        *sum += w * f;
                    }
                }
            }
        }
        near(integrals[0], sampler.electron_count(), 3e-10);
        for axis in Axis::ALL {
            let op = picture_change::position(&ctx, &mol, &h, origin, axis).unwrap();
            near(
                integrals[1 + axis.index()],
                expectation::density_matrix(&ctx, &p, &op.matrix).unwrap(),
                3e-10,
            );
        }
        for (k, (a, b)) in [
            (Axis::X, Axis::X),
            (Axis::X, Axis::Y),
            (Axis::X, Axis::Z),
            (Axis::Y, Axis::Y),
            (Axis::Y, Axis::Z),
            (Axis::Z, Axis::Z),
        ]
        .into_iter()
        .enumerate()
        {
            let op = picture_change::second_moment(&ctx, &mol, &h, origin, (a, b)).unwrap();
            near(
                integrals[4 + k],
                expectation::density_matrix(&ctx, &p, &op.matrix).unwrap(),
                3e-10,
            );
        }
    }
}

#[test]
fn ordinary_lift_limit_matches_contracted_cartesian_and_pure_spd_fields() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.2, -0.3, 0.4)).unwrap()],
        0,
        1,
    )
    .unwrap();
    for pure in [false, true] {
        let shells = (0..=2)
            .map(|l| {
                let make = if pure { Shell::new_pure } else { Shell::new };
                make(l, vec![1.3, 0.4], &[0.7, -0.2], mol.atoms[0].position, 0).unwrap()
            })
            .collect();
        let basis = BasisSet {
            name: "original spd limit".into(),
            shells,
        };
        let mut h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
        let n = basis.n_functions();
        let mut p = Matrix::square(n);
        for i in 0..n {
            for j in 0..n {
                p.set(i, j, (i as f64 + 0.3).cos() * (j as f64 + 0.3).cos());
            }
        }
        h.large_component = h.expansion.transformation().clone();
        h.small_component = Matrix::zeros(h.large_component.rows(), n);
        let primitive = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
        let sampler = Density::new(&ctx, &h, &primitive, &p).unwrap();
        let points =
            [[0.1, -0.7, 0.8], [-0.3, 0.2, 0.6], [1.2, 0.1, -0.3]].map(|r| r.map(Length::bohr));
        let got = samples(&ctx, &sampler, &points);
        let contracted = Gaussian::new(&ctx, &basis).unwrap();
        let mut expected = [0.; 3];
        field::density_into(&ctx, &contracted, &p, &points, &mut expected).unwrap();
        for (a, b) in got.into_iter().zip(expected) {
            near(a, b, 2e-13);
        }
    }
}

#[test]
fn relativistic_spd_density_matches_independently_differenced_lifted_orbitals() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.2, -0.3, 0.4)).unwrap()],
        0,
        1,
    )
    .unwrap();
    for pure in [false, true] {
        let make = if pure { Shell::new_pure } else { Shell::new };
        let basis = BasisSet {
            name: "original relativistic spd oracle".into(),
            shells: (0..=2)
                .map(|l| make(l, vec![1.3, 0.4], &[0.7, -0.2], mol.atoms[0].position, 0).unwrap())
                .collect(),
        };
        let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
        let n = basis.n_functions();
        let coefficients: Vec<_> = (0..n).map(|i| (i as f64 + 0.3).cos()).collect();
        let mut p = Matrix::square(n);
        for i in 0..n {
            for j in 0..n {
                p.set(i, j, coefficients[i] * coefficients[j]);
            }
        }
        let lift = |map: &Matrix<f64>| -> Vec<f64> {
            (0..map.rows())
                .map(|i| (0..n).map(|j| map.get(i, j) * coefficients[j]).sum())
                .collect()
        };
        let large = lift(&h.large_component);
        let small = lift(&h.small_component);
        let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
        let sampler = Density::new(&ctx, &h, &gaussian, &p).unwrap();
        let points =
            [[0.1, -0.7, 0.8], [-0.3, 0.2, 0.6], [1.2, 0.1, -0.3]].map(|r| r.map(Length::bohr));
        let got = samples(&ctx, &sampler, &points);
        let mut psi = [0.; 3];
        field::orbital_into(&ctx, &gaussian, &large, &points, &mut psi).unwrap();
        for ((point, actual), large_value) in points.into_iter().zip(got).zip(psi) {
            let mut small_norm = 0.;
            // Fourth-order differences of primitive ORBITAL VALUES only;
            // independent of the analytic derivative sampler under test.
            for axis in 0..3 {
                let step = 2e-4;
                let shifted = [-2., -1., 1., 2.].map(|s| {
                    let mut q = point;
                    q[axis] = Length::bohr(q[axis].as_bohr() + s * step);
                    q
                });
                let mut values = [0.; 4];
                field::orbital_into(&ctx, &gaussian, &small, &shifted, &mut values).unwrap();
                let derivative =
                    (values[0] - 8. * values[1] + 8. * values[2] - values[3]) / (12. * step);
                small_norm += derivative * derivative;
            }
            assert!(small_norm > 1e-4);
            near(
                actual,
                large_value.powi(2) + small_norm / (4. * SPEED_OF_LIGHT_AU.powi(2)),
                3e-12,
            );
        }
    }
}

#[test]
fn density_translates_and_rotates_with_point_and_gaussian_nuclei() {
    let points = [[0.4, -0.5, 0.6], [-1.2, 0.9, -0.8], [0.1, 0.3, -0.7]];
    let transforms: [fn([f64; 3]) -> [f64; 3]; 3] = [
        |r| r,
        |r| [r[0] + 0.7, r[1] - 0.5, r[2] + 0.3],
        |r| [-r[1], r[2], -r[0]],
    ];
    let ctx = Ctx::new();
    for finite in [false, true] {
        let mut reference = None;
        for transform in transforms {
            let (mol, basis) = system(transform);
            let nuclei =
                x2c::GaussianNuclei::from_rms_radii(&[Length::bohr(0.02), Length::bohr(0.03)])
                    .unwrap();
            let h = if finite {
                x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei)
            } else {
                x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis)
            }
            .unwrap();
            let p = supplied(&h);
            let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
            let sampler = Density::new(&ctx, &h, &gaussian, &p).unwrap();
            let transformed = points.map(|r| transform(r).map(Length::bohr));
            let got = samples(&ctx, &sampler, &transformed);
            if let Some(base) = &reference {
                for (&a, &b) in got.iter().zip(base) {
                    near(a, b, 3e-11);
                }
            } else {
                reference = Some(got);
            }
        }
    }
}

#[test]
fn native_density_composes_with_finite_box_bader_without_renormalization() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet {
        name: "original atomic basin fixture".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
    let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
    let sampler = Density::new(&ctx, &h, &gaussian, &p).unwrap();
    let grid = Grid::new([Length::bohr(-5.); 3], [Length::bohr(0.25); 3], [41; 3]).unwrap();
    let points: Vec<_> = (0..grid.len()).map(|i| grid.point(i).unwrap()).collect();
    let rho = samples(&ctx, &sampler, &points);
    let partition = Partition::new(&ctx, &grid, &rho).unwrap();
    assert_eq!(partition.basins().len(), 1);
    let mut population = [0.];
    partition
        .integrate_into(&ctx, &rho, &mut population)
        .unwrap();
    near(population[0], sampler.electron_count(), 3e-10);
    near(
        population[0],
        rho.iter().sum::<f64>() * grid.cell_volume(),
        3e-11,
    );
}

#[test]
fn density_guards_identity_symmetry_quotas_and_signed_fields() {
    let reference = Ctx::new();
    let (mol, basis) = system(|r| r);
    let h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let p = supplied(&h);
    let gaussian = Gaussian::new(&reference, h.expansion.basis()).unwrap();
    let sampler = Density::new(&reference, &h, &gaussian, &p).unwrap();
    let hash_short = Ctx::new().with_memory_limit(0);
    assert!(matches!(
        Density::new(&hash_short, &h, &gaussian, &p),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(hash_short.memory().used(), 0);
    let points = [[Length::bohr(0.3); 3]];
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let base = samples(&exact, &sampler, &points);
    assert_eq!(exact.memory().used(), 0);
    let mut out = [0.];
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(matches!(
        sampler.density_into(&short, &points, &mut out),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let occupied = Reservation::new(&exact, WORKSPACE_BYTES).unwrap();
    assert!(matches!(
        sampler.density_into(&exact, &points, &mut out),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(exact.memory().used(), WORKSPACE_BYTES);
    drop(occupied);
    assert!(sampler.density_into(&exact, &points, &mut []).is_err());
    assert!(
        sampler
            .density_into(&exact, &[[Length::bohr(f64::NAN); 3]], &mut out)
            .is_err()
    );
    assert_eq!(exact.memory().used(), 0);
    let mut wrong = h.expansion.basis().clone();
    wrong.shells.reverse();
    let wrong = Gaussian::new(&reference, &wrong).unwrap();
    assert!(Density::new(&reference, &h, &wrong, &p).is_err());
    assert!(Density::new(&reference, &h, &gaussian, &Matrix::square(1)).is_err());
    let mut bad = p.clone();
    bad.set(0, 1, bad.get(0, 1) + 1e-15);
    assert!(Density::new(&reference, &h, &gaussian, &bad).is_err());
    bad.set(0, 0, f64::NAN);
    assert!(Density::new(&reference, &h, &gaussian, &bad).is_err());
    let mut negative = p.clone();
    for i in 0..2 {
        for j in 0..2 {
            negative.set(i, j, -p.get(i, j));
        }
    }
    let signed = Density::new(&reference, &h, &gaussian, &negative).unwrap();
    near(samples(&exact, &signed, &points)[0], -base[0], 1e-15);
    near(signed.electron_count(), -sampler.electron_count(), 1e-15);
    exact.cancel_token().cancel();
    assert!(matches!(
        sampler.density_into(&exact, &points, &mut out),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        Density::new(&exact, &h, &gaussian, &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
}

// Fault injection deliberately preserves identity while breaking the provider
// contract: consumers must still reject nonfinite outputs and cancellation.
struct Fault<'a> {
    gaussian: Gaussian<'a>,
    cancel: bool,
}
impl Basis for Fault<'_> {
    type Value = f64;
    fn dimension(&self) -> usize {
        self.gaussian.dimension()
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        self.gaussian.content_hash(ctx)
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        let g = g.unwrap();
        self.gaussian.evaluate_point(ctx, p, v, Some(g))?;
        if self.cancel {
            ctx.cancel_token().cancel();
        } else {
            g[0] = f64::INFINITY;
        }
        Ok(())
    }
}

#[test]
fn provider_failures_and_mutated_lifts_are_refused_without_leaking_scratch() {
    let reference = Ctx::new();
    let (mol, basis) = system(|r| r);
    let mut h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let p = supplied(&h);
    for cancel in [false, true] {
        let faulty = Fault {
            gaussian: Gaussian::new(&reference, h.expansion.basis()).unwrap(),
            cancel,
        };
        let sampler = Density::new(&reference, &h, &faulty, &p).unwrap();
        let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
        let result = sampler.density_into(&ctx, &[[Length::bohr(0.3); 3]], &mut [0.]);
        if cancel {
            assert!(matches!(result, Err(QError::Cancelled { .. })));
        } else {
            assert!(matches!(result, Err(QError::Numeric { .. })));
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    // Finite but extreme lifts can overflow only during point contraction.
    h.large_component.set(0, 0, f64::MAX);
    let gaussian = Gaussian::new(&reference, h.expansion.basis()).unwrap();
    let sampler = Density::new(&reference, &h, &gaussian, &p).unwrap();
    let sampling = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    assert!(matches!(
        sampler.density_into(&sampling, &[[Length::bohr(0.3); 3]], &mut [0.]),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(sampling.memory().used(), 0);
    h.small_component.set(0, 0, f64::NAN);
    let gaussian = Gaussian::new(&reference, h.expansion.basis()).unwrap();
    assert!(Density::new(&reference, &h, &gaussian, &p).is_err());
}

#[test]
fn sampling_bits_are_independent_of_workers_and_chunking() {
    let ctx = Ctx::new();
    let (mol, basis) = system(|r| r);
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = supplied(&h);
    let gaussian = Gaussian::new(&ctx, h.expansion.basis()).unwrap();
    let erased: &dyn Basis<Value = f64> = &gaussian;
    let sampler = Density::new(&ctx, &h, erased, &p).unwrap();
    let points: Vec<_> = (0..517)
        .map(|i| [f64::from(i) * 0.003, -0.2, 0.3].map(Length::bohr))
        .collect();
    let baseline = samples(&ctx, &sampler, &points);
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for chunk in [1, 17, 256, 517] {
                let got: Vec<_> = points
                    .chunks(chunk)
                    .flat_map(|p| samples(&ctx, &sampler, p))
                    .collect();
                assert_eq!(
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    baseline.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        });
    }
}
