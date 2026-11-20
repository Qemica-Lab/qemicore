use super::*;
use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::{BasisSet, Shell, contraction::decontract};
use qemicore_common::units::Length;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::{
    dual::Dual,
    quadrature::{gauss_legendre, gauss_legendre_on},
};

fn model(radii: &[f64]) -> GaussianNuclei {
    GaussianNuclei::from_rms_radii(&radii.iter().map(|&r| Length::bohr(r)).collect::<Vec<_>>())
        .unwrap()
}
fn coords(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom {
                z: 1,
                position: Point::bohr(0.1, -0.2, -0.7),
            },
            Atom {
                z: 1,
                position: Point::bohr(-0.2, 0.3, 0.7),
            },
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(error < tol, "{error:e} >= {tol:e}");
}

#[test]
fn finite_gaussian_centered_s_integrals_match_closed_forms() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom {
            z: 2,
            position: Point::bohr(0.0, 0.0, 0.0),
        }],
        0,
        1,
    )
    .unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    for alpha in [0.7, 2.3] {
        basis.shells = vec![Shell::new(0, vec![alpha], &[1.0], mol.atoms[0].position, 0).unwrap()];
        for radius in [1e-8, 1e-4, 0.4, 1.0, 1e3] {
            let nuclei = model(&[radius]);
            let got = gaussian_nuclear_integrals(&ctx, &mol, &basis, &nuclei).unwrap();
            let p = 2.0 * alpha;
            let zeta = nuclei.exponents()[0];
            let v = -4.0 * (p / std::f64::consts::PI).sqrt() * (zeta / (p + zeta)).sqrt();
            let w = 4.0 * alpha * alpha * v * (1.0 / p + 0.5 / (p + zeta));
            assert!((got.potential.get(0, 0) - v).abs() < 1e-12);
            assert!((got.momentum_potential.get(0, 0) - w).abs() < 2e-12);
            assert_eq!(got.nuclear_model, NuclearModel::Gaussian(nuclei.clone()));
            assert_eq!(
                nuclei.repulsion(&ctx, &mol).unwrap().as_hartree().to_bits(),
                0
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn finite_gaussian_recovers_point_nucleus_integrals_without_changing_point_metadata() {
    let ctx = Ctx::new();
    let (mol, mut basis) = system();
    for pure in [false, true] {
        basis.shells.clear();
        for (atom, a) in mol.atoms.iter().enumerate() {
            for l in 0..=2 {
                let mut s = Shell::new(l, vec![0.7, 1.9], &[0.8, -0.15], a.position, atom).unwrap();
                s.pure = pure;
                basis.shells.push(s);
            }
        }
        let point = point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
        let finite = gaussian_nuclear_integrals(&ctx, &mol, &basis, &model(&[1e-8; 2])).unwrap();
        near(&point.potential, &finite.potential, 2e-12);
        near(&point.momentum_potential, &finite.momentum_potential, 2e-11);
        assert_eq!(point.nuclear_model, NuclearModel::Point);
        assert_eq!(point.overlap.as_slice(), finite.overlap.as_slice());
        assert_eq!(point.kinetic.as_slice(), finite.kinetic.as_slice());
    }
}

#[test]
fn finite_gaussian_w_matches_mixed_basis_center_derivatives_for_s_p_d() {
    let ctx = Ctx::new();
    let nuclei = [(2.0, [0.2, -0.3, 0.4], 0.7), (1.0, [-0.4, 0.1, -0.2], 3.0)];
    for pure in [false, true] {
        for l in 0..=2 {
            for k in 0..=2 {
                let mut a = Shell::new(
                    l,
                    vec![0.8, 0.3],
                    &[0.7, -0.1],
                    Point::bohr(0.1, -0.2, 0.0),
                    0,
                )
                .unwrap();
                let mut b = Shell::new(
                    k,
                    vec![0.5, 1.3],
                    &[0.6, 0.2],
                    Point::bohr(0.3, 0.2, 0.5),
                    1,
                )
                .unwrap();
                a.pure = pure;
                b.pure = pure;
                let (ai, bj) = (coords(a.center), coords(b.center));
                let (_, w) = md::gaussian_nuclear_at(&ctx, &a, &b, ai, bj, &nuclei).unwrap();
                let mut fd = vec![0.0; w.len()];
                let h = 2e-4;
                for axis in 0..3 {
                    for x in [-1.0, 1.0] {
                        for y in [-1.0, 1.0] {
                            let (mut aa, mut bb) = (ai, bj);
                            aa[axis] += x * h;
                            bb[axis] += y * h;
                            let (v, _) =
                                md::gaussian_nuclear_at(&ctx, &a, &b, aa, bb, &nuclei).unwrap();
                            for (d, v) in fd.iter_mut().zip(v) {
                                *d += x * y * v / (4.0 * h * h);
                            }
                        }
                    }
                }
                for (a, b) in w.iter().zip(fd) {
                    assert!((a - b).abs() < 2e-6, "{l},{k}, pure={pure}: {a} vs {b}");
                }
            }
        }
    }
}

#[test]
fn finite_gaussian_geometry_duals_and_translation_sum_rule() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let mut a = Shell::new(
            1,
            vec![0.8, 0.3],
            &[0.7, -0.1],
            Point::bohr(0.1, -0.2, 0.0),
            0,
        )
        .unwrap();
        let mut b = Shell::new(
            2,
            vec![0.5, 1.3],
            &[0.6, 0.2],
            Point::bohr(0.3, 0.2, 0.5),
            1,
        )
        .unwrap();
        a.pure = pure;
        b.pure = pure;
        let centers = [coords(a.center), coords(b.center), [0.2, -0.3, 0.4]];
        let mut sum = vec![0.0; 2 * a.size() * b.size()];
        for site in 0..3 {
            let mut seed = centers.map(|p| p.map(Dual::constant));
            seed[site][0].derivative = 1.0;
            let (v, w) =
                md::gaussian_nuclear_at(&ctx, &a, &b, seed[0], seed[1], &[(2.0, seed[2], 0.7)])
                    .unwrap();
            let (mut plus, mut minus) = (centers, centers);
            plus[site][0] += 1e-5;
            minus[site][0] -= 1e-5;
            let (vp, wp) =
                md::gaussian_nuclear_at(&ctx, &a, &b, plus[0], plus[1], &[(2.0, plus[2], 0.7)])
                    .unwrap();
            let (vm, wm) =
                md::gaussian_nuclear_at(&ctx, &a, &b, minus[0], minus[1], &[(2.0, minus[2], 0.7)])
                    .unwrap();
            for (((actual, p), m), s) in v
                .iter()
                .chain(&w)
                .zip(vp.iter().chain(&wp))
                .zip(vm.iter().chain(&wm))
                .zip(&mut sum)
            {
                assert!((actual.derivative - (p - m) / 2e-5).abs() < 2e-8);
                *s += actual.derivative;
            }
        }
        assert!(sum.iter().all(|x| x.abs() < 2e-11));
    }
}

#[test]
fn finite_gaussian_integrals_recontract_and_hamiltonian_lifts_match_explicit_dirac_blocks() {
    let ctx = Ctx::new();
    let (mol, mut basis) = system();
    let nuclei = model(&[0.4, 0.7]);
    for pure in [false, true] {
        basis.shells.clear();
        for (atom, a) in mol.atoms.iter().enumerate() {
            for l in 0..=2 {
                let mut s = Shell::new(l, vec![0.7, 1.9], &[0.8, -0.15], a.position, atom).unwrap();
                s.pure = pure;
                basis.shells.push(s);
            }
        }
        let expansion = decontract(&ctx, &basis, 128).unwrap();
        let original = gaussian_nuclear_integrals(&ctx, &mol, &basis, &nuclei).unwrap();
        let primitive = gaussian_nuclear_integrals(&ctx, &mol, expansion.basis(), &nuclei).unwrap();
        near(
            &original.potential,
            &congruence(expansion.transformation(), &primitive.potential).unwrap(),
            2e-12,
        );
        near(
            &original.momentum_potential,
            &congruence(expansion.transformation(), &primitive.momentum_potential).unwrap(),
            2e-11,
        );
    }
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let h = gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap();
    let ints = gaussian_nuclear_integrals(&ctx, &mol, h.expansion.basis(), &nuclei).unwrap();
    let cross = h
        .large_component
        .transpose()
        .matmul(&ints.kinetic)
        .unwrap()
        .matmul(&h.small_component)
        .unwrap();
    let lower = scale(
        &ints.momentum_potential,
        1.0 / (4.0 * SPEED_OF_LIGHT_AU.powi(2)),
    )
    .axpy(-1.0, &ints.kinetic)
    .unwrap();
    let explicit = congruence(&h.large_component, &ints.potential)
        .unwrap()
        .axpy(1.0, &cross)
        .unwrap()
        .axpy(1.0, &cross.transpose())
        .unwrap()
        .axpy(1.0, &congruence(&h.small_component, &lower).unwrap())
        .unwrap();
    near(&h.hcore, &explicit, 2e-11);
    assert_eq!(h.nuclear_model, NuclearModel::Gaussian(nuclei));
    assert!(h.metric_residual < 1e-11);
    let point = point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    assert!(h.hcore.axpy(-1.0, &point.hcore).unwrap().max_abs() > 1e-4);
    let small = gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &model(&[1e-8; 2])).unwrap();
    near(&point.hcore, &small.hcore, 2e-10);
}

#[test]
fn finite_gaussian_nuclear_repulsion_matches_independent_convolution_and_dual_force() {
    let ctx = Ctx::new();
    let (mut mol, _) = system();
    let nuclei = model(&[0.4, 0.7]);
    let rho = 1.5 / (0.4_f64.powi(2) + 0.7_f64.powi(2));
    let (nodes, weights) = gauss_legendre_on(80, 0.0, 1.0);
    for distance in [0.0, 0.1, 1.0, 4.0] {
        mol.atoms[0].position = Point::bohr(0.0, 0.0, 0.0);
        mol.atoms[1].position = Point::bohr(distance, 0.0, 0.0);
        let reference = 2.0
            * (rho / std::f64::consts::PI).sqrt()
            * nodes
                .iter()
                .zip(&weights)
                .map(|(&t, &w)| w * (-rho * distance * distance * t * t).exp())
                .sum::<f64>();
        let actual = nuclei.repulsion(&ctx, &mol).unwrap().as_hartree();
        assert!((actual - reference).abs() < 2e-13);
        let mut positions = mol
            .atoms
            .iter()
            .map(|a| coords(a.position).map(Dual::constant))
            .collect::<Vec<_>>();
        positions[1][0].derivative = 1.0;
        let derivative = nuclei
            .repulsion_at(&ctx, &mol, &positions)
            .unwrap()
            .derivative;
        let h = 1e-5;
        mol.atoms[1].position.x = distance + h;
        let plus = nuclei.repulsion(&ctx, &mol).unwrap().as_hartree();
        mol.atoms[1].position.x = distance - h;
        let minus = nuclei.repulsion(&ctx, &mol).unwrap().as_hartree();
        assert!((derivative - (plus - minus) / (2.0 * h)).abs() < 2e-10);
    }
}

#[test]
fn finite_gaussian_inputs_memory_and_cancellation_are_checked_and_released() {
    for radius in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e-9, 1001.0] {
        assert!(GaussianNuclei::from_rms_radii(&[Length::bohr(radius)]).is_err());
    }
    assert!(GaussianNuclei::from_rms_radii(&[]).is_err());
    assert!(GaussianNuclei::from_rms_radii(&[Length::bohr(0.1); 129]).is_err());
    let (mol, basis) = system();
    let nuclei = model(&[0.4, 0.7]);
    let ctx = Ctx::new();
    let short = model(&[0.4]);
    assert!(gaussian_nuclear_integrals(&ctx, &mol, &basis, &short).is_err());
    assert!(gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &short).is_err());
    assert!(gaussian_nuclear_work_plan(&ctx, &mol, &basis, &short).is_err());
    assert!(short.repulsion(&ctx, &mol).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let limited = Ctx::new().with_memory_limit(1 << 20);
    assert_eq!(
        gaussian_nuclear_integrals(&limited, &mol, &basis, &nuclei)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
    let plan = gaussian_nuclear_work_plan(&ctx, &mol, &basis, &nuclei).unwrap();
    let admitted = Ctx::new().with_memory_limit(plan.memory_bytes);
    drop(gaussian_nuclear_hamiltonian(&admitted, &mol, &basis, &nuclei).unwrap());
    assert_eq!(admitted.memory().used(), 0);
    let kept = gaussian_nuclear_integrals(&ctx, &mol, &basis, &nuclei).unwrap();
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(kept);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        gaussian_nuclear_integrals(&ctx, &mol, &basis, &nuclei)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        gaussian_nuclear_work_plan(&ctx, &mol, &basis, &nuclei)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        nuclei.repulsion(&ctx, &mol).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn finite_gaussian_results_are_bitwise_thread_independent() {
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let (mol, basis) = system();
                let nuclei = model(&[0.4, 0.7]);
                let h = gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap();
                let mut bits = [&h.hcore, &h.overlap, &h.large_component, &h.small_component]
                    .into_iter()
                    .flat_map(|m| m.as_slice().iter().map(|v| v.to_bits()))
                    .collect::<Vec<_>>();
                bits.push(nuclei.repulsion(&ctx, &mol).unwrap().as_hartree().to_bits());
                bits
            })
    };
    assert_eq!(evaluate(1), evaluate(2));
    assert_eq!(evaluate(1), evaluate(8));
}

#[test]
fn finite_gaussian_radii_follow_atom_order_and_rigid_motion_preserves_operators() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let nuclei = model(&[0.4, 0.7]);
    let original = gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap();
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        let p = atom.position;
        atom.position = Point::bohr(p.z + 1.0, p.x + 2.0, p.y - 3.0);
    }
    let moved_basis = BasisSet::build("STO-3G", &moved).unwrap();
    let transformed = gaussian_nuclear_hamiltonian(&ctx, &moved, &moved_basis, &nuclei).unwrap();
    near(&original.hcore, &transformed.hcore, 2e-10);
    near(&original.overlap, &transformed.overlap, 2e-12);
    let repulsion = nuclei.repulsion(&ctx, &mol).unwrap().as_hartree();
    assert!((nuclei.repulsion(&ctx, &moved).unwrap().as_hartree() - repulsion).abs() < 2e-14);
    moved.atoms.swap(0, 1);
    let swapped_model = model(&[0.7, 0.4]);
    let swapped_basis = BasisSet::build("STO-3G", &moved).unwrap();
    let swapped =
        gaussian_nuclear_hamiltonian(&ctx, &moved, &swapped_basis, &swapped_model).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((original.hcore.get(i, j) - swapped.hcore.get(1 - i, 1 - j)).abs() < 2e-10);
        }
    }
    assert_eq!(swapped.nuclear_model, NuclearModel::Gaussian(swapped_model));
    assert_eq!(nuclei.rms_radii(), &[Length::bohr(0.4), Length::bohr(0.7)]);
}

#[path = "gaussian_tests/quadrature.rs"]
mod quadrature;

/// The pair energy to the order the Boys ladder is certified to, and its
/// refusal above. The curvature is checked twice: against the closed form
/// `c [4ρ²x² F₂(T) − 2ρ F₁(T)]` with both Boys values by direct quadrature,
/// and against a central difference of the dual force whose error is read off
/// the step, as three times the change on doubling it plus the force's own
/// certified error divided by the step.
#[test]
fn finite_gaussian_nuclear_repulsion_is_certified_to_second_order_and_refuses_third() {
    use qemicore_tensor::dual::HyperDual;
    let ctx = Ctx::new();
    let (mut mol, _) = system();
    let nuclei = model(&[0.4, 0.7]);
    let rho = 1.5 / (0.4_f64.powi(2) + 0.7_f64.powi(2));
    let scale = 2.0 * (rho / std::f64::consts::PI).sqrt();
    let (nodes, weights) = gauss_legendre_on(80, 0.0, 1.0);
    let boys = |n: i32, t: f64| {
        nodes
            .iter()
            .zip(&weights)
            .map(|(&u, &w)| w * u.powi(2 * n) * (-t * u * u).exp())
            .sum::<f64>()
    };
    mol.atoms[0].position = Point::bohr(0.0, 0.0, 0.0);
    let force = |x: f64| {
        let positions = [
            [0.0; 3].map(Dual::constant),
            [Dual::variable(x), Dual::constant(0.0), Dual::constant(0.0)],
        ];
        nuclei
            .repulsion_at(&ctx, &mol, &positions)
            .unwrap()
            .derivative
    };
    assert_eq!(crate::boys::BOYS_CERTIFICATE.order(), 2);
    for distance in [0.1, 1.0, 4.0, 7.5] {
        let positions = [
            [0.0; 3].map(|x| HyperDual::directions(x, 0.0, 0.0)),
            [
                HyperDual::directions(distance, 1.0, 1.0),
                HyperDual::directions(0.0, 0.0, 0.0),
                HyperDual::directions(0.0, 0.0, 0.0),
            ],
        ];
        let nested = nuclei.repulsion_at(&ctx, &mol, &positions).unwrap();
        let curvature = nested.derivative.derivative;
        let t = rho * distance * distance;
        let closed =
            scale * (4.0 * rho * rho * distance * distance * boys(2, t) - 2.0 * rho * boys(1, t));
        assert!(
            (curvature - closed).abs() < 1e-13 * closed.abs().max(1.0),
            "{curvature} != {closed}"
        );
        assert_eq!(nested.value.derivative.to_bits(), force(distance).to_bits());
        let h = 1e-4;
        let fine = (force(distance + h) - force(distance - h)) / (2.0 * h);
        let coarse = (force(distance + 2.0 * h) - force(distance - 2.0 * h)) / (4.0 * h);
        let certified = crate::boys::BOYS_CERTIFICATE.tolerance(1) * force(distance).abs();
        let allowed = (coarse - fine).abs() + certified.max(crate::boys::ASYMPTOTIC_TAIL) / h;
        assert!(
            allowed < 1e-6 * closed.abs(),
            "the step leaves a vacuous test"
        );
        assert!(
            (curvature - fine).abs() <= allowed,
            "{curvature} != {fine} (allowed {allowed:e})"
        );
    }
    let third = |x: f64| Dual {
        value: HyperDual::directions(x, 1.0, 1.0),
        derivative: HyperDual::directions(1.0, 0.0, 0.0),
    };
    let constant = Dual::constant(HyperDual::directions(0.0, 0.0, 0.0));
    let refused = nuclei
        .repulsion_at(
            &ctx,
            &mol,
            &[[constant; 3], [third(1.0), constant, constant]],
        )
        .unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("boys_ladder_real_into"), "{text}");
    assert!(text.contains("through derivative order 2"), "{text}");
}

/// The two shell kernels that return `Result` above the Boys ladder refuse a
/// third-order scalar themselves, by name, instead of leaving it to the
/// ladder's panic.
#[test]
fn nuclear_shell_kernels_refuse_a_third_order_scalar_by_name() {
    use qemicore_tensor::dual::{HyperDual, Real};
    type Third = Dual<HyperDual>;
    assert_eq!(
        <Third as Real>::ORDER,
        crate::boys::BOYS_CERTIFICATE.order() + 1
    );
    let ctx = Ctx::new();
    let a = Shell::new(
        1,
        vec![0.8, 0.3],
        &[0.7, -0.1],
        Point::bohr(0.1, -0.2, 0.0),
        0,
    )
    .unwrap();
    let b = Shell::new(
        2,
        vec![0.5, 1.3],
        &[0.6, 0.2],
        Point::bohr(0.3, 0.2, 0.5),
        1,
    )
    .unwrap();
    let centers = [coords(a.center), coords(b.center), [0.2, -0.3, 0.4]];
    let third = centers.map(|p| {
        p.map(|x| Dual {
            value: HyperDual::directions(x, 1.0, 1.0),
            derivative: HyperDual::directions(1.0, 0.0, 0.0),
        })
    });
    let refusals = [
        md::gaussian_nuclear_at(&ctx, &a, &b, third[0], third[1], &[(2.0, third[2], 0.7)])
            .unwrap_err(),
        md::momentum_potential_at(&ctx, &a, &b, third[0], third[1], &[(2.0, third[2])])
            .unwrap_err(),
    ];
    for refused in refusals {
        assert_eq!(refused.code(), "UNSUPPORTED");
        let text = refused.to_string();
        assert!(text.contains("boys_ladder_real_into"), "{text}");
        assert!(text.contains("through derivative order 2"), "{text}");
    }
    // The certified depth is unaffected, and its value channel is the plain one.
    let second = third.map(|p| p.map(|x| x.value));
    let (v, _) =
        md::gaussian_nuclear_at(&ctx, &a, &b, second[0], second[1], &[(2.0, second[2], 0.7)])
            .unwrap();
    let (plain, _) = md::gaussian_nuclear_at(
        &ctx,
        &a,
        &b,
        centers[0],
        centers[1],
        &[(2.0, centers[2], 0.7)],
    )
    .unwrap();
    for (nested, plain) in v.iter().zip(&plain) {
        assert_eq!(nested.value.value.to_bits(), plain.to_bits());
    }
    assert!(
        md::momentum_potential_at(&ctx, &a, &b, second[0], second[1], &[(2.0, second[2])]).is_ok()
    );
}
