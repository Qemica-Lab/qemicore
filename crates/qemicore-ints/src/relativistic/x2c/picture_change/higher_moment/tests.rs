use super::super::{position, second_moment};
use super::*;
use crate::{MdEngine, OneElectronOperator, operator::MolecularOperator, relativistic::x2c};
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_mol::Atom;
use qemicore_tensor::{linalg::eigh, operator::OneBody};

fn coords(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}

/// Uncontracted s, s and p functions on an off-axis pair, so that the
/// contracted and primitive spaces coincide and no component vanishes.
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
        Shell::new(1, vec![0.9], &[1.], mol.atoms[1].position, 1).unwrap(),
    ];
    (mol, basis)
}

/// Every distinct rank-three and rank-four component.
fn components() -> Vec<Vec<Axis>> {
    Axis::TRIPLES
        .iter()
        .map(|&(a, b, c)| vec![a, b, c])
        .chain(
            Axis::QUADRUPLES
                .iter()
                .map(|&(a, b, c, d)| vec![a, b, c, d]),
        )
        .collect()
}

fn count(axes: &[Axis]) -> [u8; 3] {
    let mut out = [0; 3];
    for axis in axes {
        out[axis.index()] += 1;
    }
    out
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tolerance, "{error:e} >= {tolerance:e}");
}

fn close(got: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(got.len(), expected.len());
    for (x, y) in got.iter().zip(expected) {
        assert!(
            (x - y).abs() < tolerance * y.abs().max(1.),
            "{label}: {x} != {y}"
        );
    }
}

/// The differentiated moment is held against the hand-raised Hermite kernels
/// that already serve ranks one and two, the kinetic identity `p.1.p = 2T`,
/// and the engine's ordinary third moments. None of those references takes a
/// derivative of a moment.
#[test]
fn blocks_match_explicit_lower_rank_kernels_kinetic_identity_and_ordinary_third_moments() {
    let ctx = Ctx::new();
    let origin = [0.2, -0.4, 0.3];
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
                let label = format!("{li}/{lj}/{pure}");
                let (overlap, kinetic) = md::overlap_kinetic_block(&a, &b);
                let (large, small) = blocks(&a, &b, origin, [0; 3]).unwrap();
                close(&large, &overlap, 1e-13, &label);
                let twice: Vec<_> = kinetic.iter().map(|t| 2. * t).collect();
                close(&small, &twice, 4e-12, &label);
                for axis in Axis::ALL {
                    let (large, small) = blocks(&a, &b, origin, count(&[axis])).unwrap();
                    let expected: Vec<_> = md::dipole_block(&a, &b, axis)
                        .iter()
                        .zip(&overlap)
                        .map(|(r, s)| r - origin[axis.index()] * s)
                        .collect();
                    close(&large, &expected, 2e-13, &label);
                    let explicit =
                        md::momentum_position_at(&ctx, &a, &b, av, bv, origin, axis).unwrap();
                    close(&small, &explicit, 4e-12, &label);
                }
                for (k, l) in Axis::PAIRS {
                    let (large, small) = blocks(&a, &b, origin, count(&[k, l])).unwrap();
                    let explicit =
                        md::second_moment_rkb_at(&ctx, &a, &b, av, bv, origin, (k, l)).unwrap();
                    close(&large, &explicit.0, 2e-13, &label);
                    close(&small, &explicit.1, 4e-12, &label);
                }
                for (k, l, m) in Axis::TRIPLES {
                    let (large, _) = blocks(&a, &b, [0.; 3], count(&[k, l, m])).unwrap();
                    close(
                        &large,
                        &md::third_moment_block(&a, &b, (k, l, m)),
                        2e-13,
                        &label,
                    );
                }
            }
        }
    }
}

/// Independent separable real-space integration of `φ f φ` and `∇φ.f∇φ` with
/// the Gaussians differentiated by hand: no Hermite or dual recurrence.
#[test]
fn third_and_fourth_moment_blocks_match_independent_real_space_quadrature() {
    let a = Shell::new(2, vec![0.8], &[1.], Point::bohr(0.1, -0.2, 0.), 0).unwrap();
    let b = Shell::new(1, vec![1.3], &[1.], Point::bohr(0.3, 0.2, 0.5), 1).unwrap();
    let (av, bv) = (coords(a.center), coords(b.center));
    let origin = [0.2, -0.4, 0.3];
    let (nodes, weights) = qemicore_tensor::quadrature::gauss_legendre_on(96, -10., 10.);
    for axes in components() {
        let powers = count(&axes);
        let (large, small) = blocks(&a, &b, origin, powers).unwrap();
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
                // Index 3 is the undifferentiated product; 0..3 differentiate
                // both Gaussians along that direction.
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
                            sum += w
                                * f(ia[k], 0.8, x - av[k])
                                * f(ib[k], 1.3, x - bv[k])
                                * (x - origin[k]).powi(i32::from(powers[k]));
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
                let (l, s) = (sums[0] * norm, sums[1] * norm);
                assert!(
                    (large[slot] - l).abs() < 2e-12 * l.abs().max(1.),
                    "{axes:?} large {} != {l}",
                    large[slot]
                );
                assert!(
                    (small[slot] - s).abs() < 2e-11 * s.abs().max(1.),
                    "{axes:?} small {} != {s}",
                    small[slot]
                );
            }
        }
    }
}

/// The operators of every lower rank about the coordinate origin: the lifted
/// metric, and the position and second-moment operators of the sibling
/// modules, which do not use this module's kernel.
fn about_zero(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    axes: &[Axis],
) -> Matrix<f64> {
    let zero = Point::bohr(0., 0., 0.);
    match axes {
        [] => h.overlap.clone(),
        [a] => position(ctx, mol, h, zero, *a).unwrap().matrix.clone(),
        [a, b] => second_moment(ctx, mol, h, zero, (*a, *b))
            .unwrap()
            .matrix
            .clone(),
        _ => higher_moment(ctx, mol, h, zero, axes)
            .unwrap()
            .matrix
            .clone(),
    }
}

#[test]
fn recontracted_higher_moments_match_explicit_lifts_axis_order_and_origin_shifts() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(-0.3, 0.1, -0.8)).unwrap(),
            Atom::new("H", Point::bohr(0.9, -0.6, 1.7)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    assert!(h.expansion.basis().n_functions() > basis.n_functions());
    // Only the Hamiltonian's own retained arrays stay charged afterwards.
    let held = ctx.memory().used();
    let origin = [0.2, -0.3, 0.4];
    let at = Point::bohr(origin[0], origin[1], origin[2]);
    for axes in components() {
        let shifted = higher_moment(&ctx, &mol, &h, at, &axes).unwrap();
        assert_eq!(shifted.powers, count(&axes));
        assert_eq!(
            shifted.origin_bohr.map(f64::to_bits),
            origin.map(f64::to_bits)
        );
        let mut reversed = axes.clone();
        reversed.reverse();
        let swapped = higher_moment(&ctx, &mol, &h, at, &reversed).unwrap();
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
        // Π_a (r_a - O_a) expanded over every subset of the factors that keeps
        // its r; the others contribute -O_a. Picture change is linear.
        let mut expected = Matrix::square(basis.n_functions());
        for mask in 0_u32..1 << axes.len() {
            let mut kept = Vec::new();
            let mut factor = 1.;
            for (bit, axis) in axes.iter().enumerate() {
                if mask >> bit & 1 == 1 {
                    kept.push(*axis);
                } else {
                    factor *= -origin[axis.index()];
                }
            }
            expected = expected
                .axpy(factor, &about_zero(&ctx, &mol, &h, &kept))
                .unwrap();
        }
        near(
            &shifted.matrix,
            &expected,
            5e-10 * expected.max_abs().max(1.),
        );
        let (l, s) = primitive(&ctx, h.expansion.basis(), origin, shifted.powers).unwrap();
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
        near(
            &shifted.matrix,
            &explicit,
            2e-12 * explicit.max_abs().max(1.),
        );
    }
    assert_eq!(ctx.memory().used(), held);
}

/// For one electron the X2C energy is the Dirac eigenvalue, so adding
/// `λ f` to `V` and `λ p.f.p` to `W` and decoupling again gives an energy
/// whose slope at zero is the expectation of the lifted operator. Two steps
/// are extrapolated; nothing here calls the transformation under test.
#[test]
fn one_electron_higher_moments_match_redecoupled_field_gradient_energy_derivatives() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let primitive_basis = h.expansion.basis();
    assert_eq!(primitive_basis.n_functions(), basis.n_functions());
    let ints = x2c::point_nuclear_integrals(&ctx, &mol, primitive_basis).unwrap();
    let (_, inverse) = x2c::roots(&ctx, &ints.overlap).unwrap();
    let (_, contracted_inverse) = x2c::roots(&ctx, &h.overlap).unwrap();
    let (_, vectors) = eigh(&ctx, &congruence(&contracted_inverse, &h.hcore).unwrap()).unwrap();
    let coefficients = contracted_inverse.matmul(&vectors).unwrap();
    let origin = [0.2, -0.1, 0.3];
    let mut largest = 0_f64;
    for axes in components() {
        let op = higher_moment(
            &ctx,
            &mol,
            &h,
            Point::bohr(origin[0], origin[1], origin[2]),
            &axes,
        )
        .unwrap();
        let expected = congruence(&coefficients, &op.matrix).unwrap().get(0, 0);
        let (l, s) = primitive(&ctx, primitive_basis, origin, op.powers).unwrap();
        let energy = |field: f64| {
            let perturbed = x2c::decouple(
                &ctx,
                &ints.overlap,
                &ints.kinetic,
                &ints.potential.axpy(field, &l).unwrap(),
                &ints.momentum_potential.axpy(field, &s).unwrap(),
            )
            .unwrap();
            eigh(&ctx, &congruence(&inverse, &perturbed.hcore).unwrap())
                .unwrap()
                .0[0]
        };
        let slope = |step: f64| (energy(step) - energy(-step)) / (2. * step);
        let coarse = slope(1e-3);
        let fine = slope(5e-4);
        let extrapolated = (4. * fine - coarse) / 3.;
        assert!(
            (coarse - expected).abs() < 3e-6 * expected.abs().max(1.),
            "{axes:?}: {coarse} != {expected}"
        );
        assert!(
            (extrapolated - expected).abs() < 2e-8 * expected.abs().max(1.),
            "{axes:?}: {extrapolated} != {expected}"
        );
        largest = largest.max(expected.abs());
    }
    // The comparison is not between zeros.
    assert!(largest > 0.5, "{largest}");
}

/// Lifts decoupled at 1, 10 and 100 times the speed of light: the lifted
/// operator approaches the engine's ordinary moment matrix, and the remainder
/// falls as 1/c².
#[test]
fn scaling_the_speed_of_light_recovers_the_ordinary_moments_as_inverse_square() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let ints = x2c::point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    let lifts: Vec<_> = [1., 10., 100.]
        .into_iter()
        .map(|scale| {
            let c = scale * SPEED_OF_LIGHT_AU;
            let decoupled = x2c::decouple_at_speed(
                &ctx,
                &ints.overlap,
                &ints.kinetic,
                &ints.potential,
                &ints.momentum_potential,
                c,
            )
            .unwrap();
            let large = decoupled.renormalization.clone();
            let small = decoupled.decoupling.matmul(&large).unwrap();
            (large, small, c)
        })
        .collect();
    let view = GaussianBasis::new(&ctx, &basis).unwrap();
    for axes in components() {
        let operator = match axes[..] {
            [a, b, c] => OneElectronOperator::ThirdMoment(a, b, c),
            [a, b, c, d] => OneElectronOperator::FourthMoment(a, b, c, d),
            _ => unreachable!(),
        };
        let ordinary = MolecularOperator::new(view, &mol, &MdEngine, operator)
            .matrix(&ctx)
            .unwrap();
        let (large, small) = primitive(&ctx, &basis, [0.; 3], count(&axes)).unwrap();
        near(&large, &ordinary, 1e-12 * ordinary.max_abs().max(1.));
        let remainder: Vec<_> = lifts
            .iter()
            .map(|(l, s, c)| {
                transform(l, s, &large, &small, *c)
                    .unwrap()
                    .axpy(-1., &ordinary)
                    .unwrap()
                    .max_abs()
            })
            .collect();
        // The correction is present at the physical speed of light and is of
        // the order (Zα)² of the moment, here Z = 2.
        let scale = ordinary.max_abs();
        assert!(
            remainder[0] > 1e-6 * scale && remainder[0] < 1e-3 * scale,
            "{axes:?}: {remainder:?} of {scale}"
        );
        for pair in remainder.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!((ratio - 100.).abs() < 2., "{axes:?}: {remainder:?}");
        }
    }
}

#[test]
fn higher_moments_enforce_rank_resource_input_and_cancellation_guards() {
    let reference = Ctx::new();
    let (mol, basis) = system();
    let mut h = x2c::point_nuclear_hamiltonian(&reference, &mol, &basis).unwrap();
    let origin = Point::bohr(0., 0., 0.);
    let axes = [Axis::X, Axis::Z, Axis::Z];
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    for rank in [0, 1, 2, 5] {
        let error = higher_moment(&ctx, &mol, &h, origin, &vec![Axis::Y; rank]).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("three or four Cartesian axes"));
    }
    let got = higher_moment(&ctx, &mol, &h, origin, &axes).unwrap();
    assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
    assert!(matches!(
        higher_moment(&ctx, &mol, &h, origin, &axes),
        Err(qemicore_common::QError::MemoryExceeded { .. })
    ));
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        higher_moment(
            &Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1),
            &mol,
            &h,
            origin,
            &axes
        )
        .is_err()
    );
    for bad in [f64::NAN, f64::INFINITY, 1.000_001e6] {
        assert!(higher_moment(&ctx, &mol, &h, Point::bohr(bad, 0., 0.), &axes).is_err());
    }
    h.small_component = Matrix::square(1);
    assert!(higher_moment(&ctx, &mol, &h, origin, &axes).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        higher_moment(&ctx, &mol, &h, origin, &axes),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
