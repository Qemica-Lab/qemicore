use super::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_mol::Atom;
use qemicore_tensor::{dual::HyperDual, linalg::eigh};

fn coordinates(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(-0.3, 0.1, -0.8)).unwrap(),
            Atom::new("H", Point::bohr(0.2, -0.2, 0.7)).unwrap(),
        ],
        2,
        2,
    )
    .unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    basis.shells = vec![
        Shell::new(0, vec![1.1], &[1.], mol.atoms[0].position, 0).unwrap(),
        Shell::new(0, vec![0.7], &[1.], mol.atoms[1].position, 1).unwrap(),
    ];
    (mol, basis)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tol, "{error:e} >= {tol:e}");
}

#[test]
fn momentum_position_matches_independent_s_gaussian_moments() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let (a, b) = (&basis.shells[0], &basis.shells[1]);
    let (alpha, beta) = (a.exponents[0], b.exponents[0]);
    let p = alpha + beta;
    let av = coordinates(mol.atoms[0].position);
    let bv = coordinates(mol.atoms[1].position);
    let centre: [f64; 3] = std::array::from_fn(|k| (alpha * av[k] + beta * bv[k]) / p);
    let overlap = md::overlap_kinetic_block(a, b).0[0];
    let origin = [0.4, -0.3, 0.1];
    for axis in Axis::ALL {
        let k = axis.index();
        let scalar = (0..3)
            .map(|d| (centre[d] - av[d]) * (centre[d] - bv[d]))
            .sum::<f64>()
            + 3. / (2. * p);
        let expected = 4.
            * alpha
            * beta
            * overlap
            * ((centre[k] - origin[k]) * scalar + (2. * centre[k] - av[k] - bv[k]) / (2. * p));
        let got = md::momentum_position_at(&ctx, a, b, av, bv, origin, axis).unwrap();
        assert!((got[0] - expected).abs() < 2e-13);
    }
}

#[test]
fn contracted_cartesian_and_pure_spd_match_mixed_position_derivatives() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        for li in 0..=2 {
            for lj in 0..=2 {
                let mut a = Shell::new(
                    li,
                    vec![0.8, 0.3],
                    &[0.7, -0.1],
                    Point::bohr(0.1, -0.2, 0.),
                    0,
                )
                .unwrap();
                let mut b = Shell::new(
                    lj,
                    vec![0.5, 1.3],
                    &[0.6, 0.2],
                    Point::bohr(0.3, 0.2, 0.5),
                    1,
                )
                .unwrap();
                a.pure = pure;
                b.pure = pure;
                let (av, bv) = (coordinates(a.center), coordinates(b.center));
                for axis in Axis::ALL {
                    let got =
                        md::momentum_position_at(&ctx, &a, &b, av, bv, [0.; 3], axis).unwrap();
                    let mut expected = vec![0.; got.len()];
                    for d in 0..3 {
                        let ai = std::array::from_fn(|k| {
                            HyperDual::directions(av[k], f64::from(k == d), 0.)
                        });
                        let bj = std::array::from_fn(|k| {
                            HyperDual::directions(bv[k], 0., f64::from(k == d))
                        });
                        for (sum, value) in
                            expected.iter_mut().zip(md::dipole_at(&a, &b, ai, bj, axis))
                        {
                            *sum += value.derivative.derivative;
                        }
                    }
                    for (x, y) in got.iter().zip(expected) {
                        assert!((x - y).abs() < 3e-12, "{li}/{lj}/{pure}: {x} vs {y}");
                    }
                }
            }
        }
    }
}

#[test]
fn momentum_position_agrees_with_real_space_product_quadrature() {
    // Independent separable polynomial integration, no Hermite/dual recurrence.
    let ctx = Ctx::new();
    let a = Shell::new(2, vec![0.8], &[1.], Point::bohr(0.1, -0.2, 0.), 0).unwrap();
    let b = Shell::new(1, vec![1.3], &[1.], Point::bohr(0.3, 0.2, 0.5), 1).unwrap();
    let (av, bv) = (coordinates(a.center), coordinates(b.center));
    let origin = [0.2, -0.4, 0.3];
    let (nodes, weights) = qemicore_tensor::quadrature::gauss_legendre_on(96, -10., 10.);
    let comps_a = qemicore_basis::ordering::cartesian_components(2);
    let comps_b = qemicore_basis::ordering::cartesian_components(1);
    for axis in Axis::ALL {
        let got = md::momentum_position_at(&ctx, &a, &b, av, bv, origin, axis).unwrap();
        for (mu, ca) in comps_a.iter().enumerate() {
            let ia = [ca.0 as usize, ca.1 as usize, ca.2 as usize];
            for (nu, cb) in comps_b.iter().enumerate() {
                let ib = [cb.0 as usize, cb.1 as usize, cb.2 as usize];
                let mut total = 0.;
                for grad in 0..3 {
                    let mut product = 1.;
                    for k in 0..3 {
                        let mut sum = 0.;
                        for (&x, &w) in nodes.iter().zip(&weights) {
                            let f = |power: usize, exponent: f64, delta: f64| {
                                let polynomial = delta.powi(i32::try_from(power).unwrap());
                                let value = if k == grad {
                                    if power == 0 {
                                        -2. * exponent * delta
                                    } else {
                                        power as f64 * delta.powi(i32::try_from(power - 1).unwrap())
                                            - 2. * exponent * delta * polynomial
                                    }
                                } else {
                                    polynomial
                                };
                                value * (-exponent * delta * delta).exp()
                            };
                            sum += w
                                * f(ia[k], 0.8, x - av[k])
                                * f(ib[k], 1.3, x - bv[k])
                                * if k == axis.index() { x - origin[k] } else { 1. };
                        }
                        product *= sum;
                    }
                    total += product;
                }
                let expected = total
                    * a.coefficients[0]
                    * b.coefficients[0]
                    * a.component_norm(ca.0, ca.1, ca.2)
                    * b.component_norm(cb.0, cb.1, cb.2);
                assert!((got[mu * b.size() + nu] - expected).abs() < 3e-12);
            }
        }
    }
}

#[test]
fn recontracted_position_matches_explicit_lift_and_origin_shift() {
    let ctx = Ctx::new();
    let (mol, _) = system();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = super::super::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let origin = [0.2, -0.1, 0.4];
    for axis in Axis::ALL {
        let got = position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), axis).unwrap();
        let shifted = position(
            &ctx,
            &mol,
            &h,
            Point::bohr(origin[0], origin[1], origin[2]),
            axis,
        )
        .unwrap();
        near(
            &shifted.matrix,
            &got.matrix.axpy(-origin[axis.index()], &h.overlap).unwrap(),
            2e-10,
        );
        let (l, s) = primitive_position(
            &ctx,
            h.expansion.basis(),
            &h.primitive.overlap,
            [0.; 3],
            axis,
        )
        .unwrap();
        let mut explicit = Matrix::square(basis.n_functions());
        for i in 0..explicit.rows() {
            for j in 0..explicit.cols() {
                let mut sum = 0.;
                for a in 0..l.rows() {
                    for b in 0..l.cols() {
                        sum +=
                            h.large_component.get(a, i) * l.get(a, b) * h.large_component.get(b, j)
                                + h.small_component.get(a, i)
                                    * s.get(a, b)
                                    * h.small_component.get(b, j)
                                    / (4. * SPEED_OF_LIGHT_AU.powi(2));
                    }
                }
                explicit.set(i, j, sum);
            }
        }
        near(&got.matrix, &explicit, 3e-13);
    }
}

#[test]
fn one_electron_position_matches_two_step_redecoupled_field_energy_derivatives() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = super::super::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let ints = super::super::point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    let (_, inv) = super::super::roots(&ctx, &ints.overlap).unwrap();
    let (_, vectors) = eigh(&ctx, &congruence(&inv, &h.hcore).unwrap()).unwrap();
    let coefficients = inv.matmul(&vectors).unwrap();
    for axis in Axis::ALL {
        let op = position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), axis).unwrap();
        let expected = congruence(&coefficients, &op.matrix).unwrap().get(0, 0);
        let (l, s) = primitive_position(&ctx, &basis, &ints.overlap, [0.; 3], axis).unwrap();
        let energy = |field| {
            let hp = super::super::decouple(
                &ctx,
                &ints.overlap,
                &ints.kinetic,
                &ints.potential.axpy(field, &l).unwrap(),
                &ints.momentum_potential.axpy(field, &s).unwrap(),
            )
            .unwrap();
            eigh(&ctx, &congruence(&inv, &hp.hcore).unwrap()).unwrap().0[0]
        };
        for step in [1e-3, 5e-4] {
            let derivative = (energy(step) - energy(-step)) / (2. * step);
            assert!(
                (derivative - expected).abs() < 2e-6,
                "{derivative} vs {expected}"
            );
        }
    }
}

#[test]
fn picture_changed_operator_enforces_live_memory_cancellation_and_shapes() {
    let reference = Ctx::new();
    let (mol, basis) = system();
    let mut h = super::super::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let got = position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), Axis::X).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert!(position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), Axis::Y).is_err());
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        position(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1),
            &mol,
            &h,
            Point::bohr(0., 0., 0.),
            Axis::X
        )
        .is_err()
    );
    assert!(position(&ctx, &mol, &h, Point::bohr(f64::NAN, 0., 0.), Axis::X).is_err());
    h.small_component = Matrix::square(1);
    assert!(position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), Axis::X).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), Axis::X),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
