use super::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_mol::Atom;
use qemicore_tensor::{
    dual::{Dual, HyperDual},
    linalg::eigh,
};

fn coords(p: Point) -> [f64; 3] {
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
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tolerance, "{error:e} >= {tolerance:e}");
}

#[test]
fn native_blocks_match_ordinary_moments_and_independent_mixed_derivatives() {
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
                let (av, bv) = (coords(a.center), coords(b.center));
                for axes in Axis::PAIRS {
                    let (large, small) =
                        md::second_moment_rkb_at(&ctx, &a, &b, av, bv, [0.; 3], axes).unwrap();
                    for (x, y) in large.iter().zip(md::second_moment_block(&a, &b, axes)) {
                        assert!((x - y).abs() < 3e-12);
                    }
                    let mut expected = vec![0.; small.len()];
                    for d in 0..3 {
                        let ai = std::array::from_fn(|k| {
                            HyperDual::directions(av[k], f64::from(k == d), 0.)
                        });
                        let bj = std::array::from_fn(|k| {
                            HyperDual::directions(bv[k], 0., f64::from(k == d))
                        });
                        let origin = [HyperDual::constant(Dual::constant(0.)); 3];
                        let blocks =
                            md::second_moment_rkb_at(&ctx, &a, &b, ai, bj, origin, axes).unwrap();
                        for (sum, x) in expected.iter_mut().zip(blocks.0) {
                            *sum += x.derivative.derivative;
                        }
                    }
                    for (x, y) in small.iter().zip(expected) {
                        assert!(
                            (x - y).abs() < 8e-12,
                            "{li}/{lj}/{pure}/{axes:?}: {x} != {y}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn momentum_second_moments_match_independent_real_space_quadrature() {
    let ctx = Ctx::new();
    let a = Shell::new(2, vec![0.8], &[1.], Point::bohr(0.1, -0.2, 0.), 0).unwrap();
    let b = Shell::new(1, vec![1.3], &[1.], Point::bohr(0.3, 0.2, 0.5), 1).unwrap();
    let (av, bv) = (coords(a.center), coords(b.center));
    let origin = [0.2, -0.4, 0.3];
    let (nodes, weights) = qemicore_tensor::quadrature::gauss_legendre_on(96, -10., 10.);
    for axes in Axis::PAIRS {
        let (large, small) = md::second_moment_rkb_at(&ctx, &a, &b, av, bv, origin, axes).unwrap();
        for (mu, ca) in qemicore_basis::ordering::cartesian_components(2)
            .iter()
            .enumerate()
        {
            let ia = [ca.0 as usize, ca.1 as usize, ca.2 as usize];
            for (nu, cb) in qemicore_basis::ordering::cartesian_components(1)
                .iter()
                .enumerate()
            {
                let ib = [cb.0 as usize, cb.1 as usize, cb.2 as usize];
                let mut sums = [0.; 2];
                for gradient in 0..4 {
                    let mut product = 1.;
                    for k in 0..3 {
                        let mut sum = 0.;
                        for (&x, &w) in nodes.iter().zip(&weights) {
                            let f = |power: usize, exponent: f64, delta: f64| {
                                let power = i32::try_from(power).unwrap();
                                let polynomial = delta.powi(power);
                                let value = if k == gradient {
                                    let lower = if power == 0 {
                                        0.
                                    } else {
                                        f64::from(power) * delta.powi(power - 1)
                                    };
                                    lower - 2. * exponent * delta * polynomial
                                } else {
                                    polynomial
                                };
                                value * (-exponent * delta * delta).exp()
                            };
                            let power =
                                i32::from(k == axes.0.index()) + i32::from(k == axes.1.index());
                            sum += w
                                * f(ia[k], 0.8, x - av[k])
                                * f(ib[k], 1.3, x - bv[k])
                                * (x - origin[k]).powi(power);
                        }
                        product *= sum;
                    }
                    sums[usize::from(gradient < 3)] += product;
                }
                let norm = a.coefficients[0]
                    * b.coefficients[0]
                    * a.component_norm(ca.0, ca.1, ca.2)
                    * b.component_norm(cb.0, cb.1, cb.2);
                let slot = mu * b.size() + nu;
                assert!((large[slot] - sums[0] * norm).abs() < 4e-12);
                assert!((small[slot] - sums[1] * norm).abs() < 8e-12);
            }
        }
    }
}

#[test]
fn recontracted_second_moments_match_explicit_lifts_axis_symmetry_and_origin_shifts() {
    let ctx = Ctx::new();
    let (mol, _) = system();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = crate::relativistic::x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let origin = [0.2, -0.3, 0.4];
    for (a, b) in Axis::PAIRS {
        let zero = second_moment(&ctx, &mol, &h, Point::bohr(0., 0., 0.), (a, b)).unwrap();
        let shifted = second_moment(
            &ctx,
            &mol,
            &h,
            Point::bohr(origin[0], origin[1], origin[2]),
            (a, b),
        )
        .unwrap();
        let swapped = second_moment(
            &ctx,
            &mol,
            &h,
            Point::bohr(origin[0], origin[1], origin[2]),
            (b, a),
        )
        .unwrap();
        assert_eq!(
            shifted
                .matrix
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            swapped
                .matrix
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        let pa = super::super::position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), a).unwrap();
        let pb = super::super::position(&ctx, &mol, &h, Point::bohr(0., 0., 0.), b).unwrap();
        let expected = zero
            .matrix
            .axpy(-origin[a.index()], &pb.matrix)
            .unwrap()
            .axpy(-origin[b.index()], &pa.matrix)
            .unwrap()
            .axpy(origin[a.index()] * origin[b.index()], &h.overlap)
            .unwrap();
        near(&shifted.matrix, &expected, 3e-10);
        let (l, s) = primitive(&ctx, h.expansion.basis(), origin, (a, b)).unwrap();
        let mut explicit = Matrix::square(basis.n_functions());
        for i in 0..explicit.rows() {
            for j in 0..explicit.cols() {
                let mut sum = 0.;
                for u in 0..l.rows() {
                    for v in 0..l.cols() {
                        sum +=
                            h.large_component.get(u, i) * l.get(u, v) * h.large_component.get(v, j)
                                + h.small_component.get(u, i)
                                    * s.get(u, v)
                                    * h.small_component.get(v, j)
                                    / (4. * SPEED_OF_LIGHT_AU.powi(2));
                    }
                }
                explicit.set(i, j, sum);
            }
        }
        near(&shifted.matrix, &explicit, 3e-13);
    }
}

#[test]
fn one_electron_second_moments_match_redecoupled_quadratic_field_derivatives() {
    use crate::relativistic::x2c;
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let ints = x2c::point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    let (_, inv) = x2c::roots(&ctx, &ints.overlap).unwrap();
    let (_, vectors) = eigh(&ctx, &congruence(&inv, &h.hcore).unwrap()).unwrap();
    let coefficients = inv.matmul(&vectors).unwrap();
    for axes in Axis::PAIRS {
        let origin = [0.2, -0.1, 0.3];
        let op = second_moment(
            &ctx,
            &mol,
            &h,
            Point::bohr(origin[0], origin[1], origin[2]),
            axes,
        )
        .unwrap();
        let expected = congruence(&coefficients, &op.matrix).unwrap().get(0, 0);
        let (l, s) = primitive(&ctx, &basis, origin, axes).unwrap();
        let energy = |field| {
            let perturbed = x2c::decouple(
                &ctx,
                &ints.overlap,
                &ints.kinetic,
                &ints.potential.axpy(field, &l).unwrap(),
                &ints.momentum_potential.axpy(field, &s).unwrap(),
            )
            .unwrap();
            eigh(&ctx, &congruence(&inv, &perturbed.hcore).unwrap())
                .unwrap()
                .0[0]
        };
        for step in [1e-3, 5e-4] {
            let got = (energy(step) - energy(-step)) / (2. * step);
            assert!(
                (got - expected).abs() < 3e-6,
                "{axes:?}: {got} != {expected}"
            );
        }
    }
}

#[test]
fn second_moments_enforce_resource_input_and_derivative_channel_guards() {
    let reference = Ctx::new();
    let (mol, basis) = system();
    let mut h =
        crate::relativistic::x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let origin = Point::bohr(0., 0., 0.);
    let axes = (Axis::X, Axis::Z);
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let got = second_moment(&ctx, &mol, &h, origin, axes).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert!(matches!(
        second_moment(&ctx, &mol, &h, origin, axes),
        Err(qemicore_common::QError::MemoryExceeded { .. })
    ));
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        second_moment(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1),
            &mol,
            &h,
            origin,
            axes
        )
        .is_err()
    );
    assert!(second_moment(&ctx, &mol, &h, Point::bohr(f64::NAN, 0., 0.), axes).is_err());
    let av = coords(basis.shells[0].center).map(Dual::constant);
    let bv = coords(basis.shells[1].center).map(Dual::constant);
    let mut poisoned = [Dual::constant(0.); 3];
    poisoned[0].derivative = f64::INFINITY;
    assert!(
        md::second_moment_rkb_at(
            &ctx,
            &basis.shells[0],
            &basis.shells[1],
            av,
            bv,
            poisoned,
            axes
        )
        .is_err()
    );
    h.small_component = Matrix::square(1);
    assert!(second_moment(&ctx, &mol, &h, origin, axes).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        second_moment(&ctx, &mol, &h, origin, axes),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
