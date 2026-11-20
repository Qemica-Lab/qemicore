use super::*;
use crate::driver::{density_from_coefficients, diagonalize, trace_product};
use qemicore_tensor::linalg;

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!(
            (a - b).abs() < tolerance,
            "{a} != {b}, tolerance {tolerance}"
        );
    }
}

fn symmetric_matrix(n: usize, scale: f64) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            #[allow(clippy::cast_precision_loss, reason = "small test dimensions")]
            let v = scale * ((i + 2 * j + 1) as f64).sin();
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
    m
}

fn integrals(n: usize) -> Repulsion {
    let b = symmetric_matrix(n, 0.13);
    let mut eri = vec![0.; n.pow(4)];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    eri[qemicore_ints::eri_index(n, i, j, k, l)] = b.get(i, j) * b.get(k, l);
                }
            }
        }
    }
    Repulsion::Dense(eri)
}

fn fock() -> Matrix<f64> {
    let mut f = Matrix::zeros(4, 4);
    // Degeneracy within occupied and virtual spaces must not cause divisions
    // by zero: these are transported frames, not canonical orbital derivatives.
    for (i, e) in [-1., -1., 0.7, 0.7].iter().enumerate() {
        f.set(i, i, *e);
    }
    f
}

fn reconverge(
    ctx: &Ctx,
    s: &Matrix<f64>,
    h: &Matrix<f64>,
    eri: &Repulsion,
    occupied: usize,
) -> Matrix<f64> {
    let n = s.rows();
    let x = linalg::sqrt_inv_sym(ctx, s, 1e-12).unwrap();
    let mut p = Matrix::zeros(n, n);
    for _ in 0..200 {
        let f = h.axpy(1., &eri.build_g(ctx, &p).unwrap()).unwrap();
        let (_, c) = diagonalize(ctx, &f, &x).unwrap();
        let next = density_from_coefficients(&c, occupied, n, 2.);
        let change = next
            .as_slice()
            .iter()
            .zip(p.as_slice())
            .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
        p = next;
        if change < 2e-14 {
            return p;
        }
    }
    panic!("independent fixed-point reference did not converge");
}

#[test]
fn metric_and_two_electron_motion_match_reconverged_density_and_property_derivatives() {
    // Fixed before comparing: 2e-7 absolute, central steps 1e-4 and 5e-5.
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let p = density_from_coefficients(&c, 2, 4, 2.);
    let g = eri.build_g(&ctx, &p).unwrap();
    let h = f.axpy(-1., &g).unwrap();
    let ds = symmetric_matrix(4, 0.18);
    let dh = symmetric_matrix(4, -0.27);
    let explicit = dh.axpy(0.3, &g).unwrap();
    let response = solve(
        &ctx,
        Reference {
            overlap: &c,
            fock: &f,
            coefficients: &c,
            occupied: 2,
            repulsion: &eri,
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: &explicit,
        },
    )
    .unwrap();
    for step in [1e-4, 5e-5] {
        let side = |t: f64| {
            let values = eri
                .as_dense()
                .unwrap()
                .iter()
                .map(|x| (1. + 0.3 * t) * x)
                .collect();
            reconverge(
                &ctx,
                &c.axpy(t, &ds).unwrap(),
                &h.axpy(t, &dh).unwrap(),
                &Repulsion::Dense(values),
                2,
            )
        };
        let plus = side(step);
        let minus = side(-step);
        let fd = soscf::scaled(&plus.axpy(-1., &minus).unwrap(), 0.5 / step);
        near(&response.density, &fd, 2e-7);
        let v = symmetric_matrix(4, 0.4);
        let dv = symmetric_matrix(4, -0.1);
        let expected = trace_product(&response.density, &v) + trace_product(&p, &dv);
        let finite = (trace_product(&plus, &v.axpy(step, &dv).unwrap())
            - trace_product(&minus, &v.axpy(-step, &dv).unwrap()))
            / (2. * step);
        assert!((expected - finite).abs() < 2e-7);
    }
    let metric_derivative = response
        .coefficients
        .transpose()
        .axpy(1., &response.coefficients)
        .unwrap()
        .axpy(1., &ds)
        .unwrap();
    near(&metric_derivative, &Matrix::zeros(4, 4), 2e-14);
    assert!((trace_product(&response.density, &c) + trace_product(&p, &ds)).abs() < 2e-13);
    // Differentiate P S P = 2 P independently of the orbital equations.
    let idempotency = response
        .density
        .matmul(&p)
        .unwrap()
        .axpy(1., &p.matmul(&response.density).unwrap())
        .unwrap()
        .axpy(1., &p.matmul(&ds).unwrap().matmul(&p).unwrap())
        .unwrap()
        .axpy(-2., &response.density)
        .unwrap();
    near(&idempotency, &Matrix::zeros(4, 4), 2e-13);
    for a in 2..4 {
        for i in 0..2 {
            assert!(response.mo_fock.get(a, i).abs() < 2e-10);
        }
    }
}

#[test]
fn gauge_rotations_direction_linearity_and_thread_counts_preserve_density_response() {
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let ds = symmetric_matrix(4, 0.18);
    let df = symmetric_matrix(4, 0.27);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &eri,
    };
    let perturbation = Perturbation {
        overlap: &ds,
        fock_explicit: &df,
    };
    let base = solve(&ctx, reference, perturbation).unwrap();
    let mut rotation = Matrix::identity(4);
    let (sin, cos) = 0.4_f64.sin_cos();
    for i in [0, 2] {
        rotation.set(i, i, cos);
        rotation.set(i + 1, i + 1, cos);
        rotation.set(i + 1, i, sin);
        rotation.set(i, i + 1, -sin);
    }
    let rotated = solve(
        &ctx,
        Reference {
            coefficients: &rotation,
            ..reference
        },
        perturbation,
    )
    .unwrap();
    near(&rotated.density, &base.density, 2e-10);
    near(
        &rotated.coefficients,
        &base.coefficients.matmul(&rotation).unwrap(),
        2e-10,
    );
    let scaled_s = soscf::scaled(&ds, -1.7);
    let scaled_f = soscf::scaled(&df, -1.7);
    let scaled = solve(
        &ctx,
        reference,
        Perturbation {
            overlap: &scaled_s,
            fock_explicit: &scaled_f,
        },
    )
    .unwrap();
    near(&scaled.density, &soscf::scaled(&base.density, -1.7), 2e-10);
    let bits = |r: &Response<'_>| {
        r.density
            .as_slice()
            .iter()
            .chain(r.coefficients.as_slice())
            .chain(r.fock.as_slice())
            .chain(r.mo_fock.as_slice())
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let current = pool.install(|| solve(&ctx, reference, perturbation).unwrap());
        assert_eq!(bits(&base), bits(&current));
    }
}

#[test]
fn native_water_density_response_matches_finite_field_and_existing_polarizability() {
    water_response(crate::driver::FockBuild::Dense);
}

#[test]
fn native_direct_water_density_response_uses_its_own_hamiltonian() {
    water_response(crate::driver::FockBuild::Direct);
}

fn water_response(fock: crate::driver::FockBuild) {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    use qemicore_mol::{Atom, Molecule, Point};
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4309, -0.8867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let settings = crate::ScfSettings {
        convergence: 1e-12,
        max_iterations: 200,
        fock,
        ..Default::default()
    };
    let prep = crate::driver::prepare(&ctx, &mol, &basis, &MdEngine, settings, 5).unwrap();
    let state = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, settings).unwrap();
    let fock = prep
        .h_core
        .axpy(1., &prep.eri.build_g(&ctx, &state.density).unwrap())
        .unwrap();
    let zero = Matrix::zeros(prep.nbf, prep.nbf);
    let v = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Dipole(qemicore_ints::Axis::Z),
            Derivative::Value,
        )
        .unwrap();
    let response = solve(
        &ctx,
        Reference {
            overlap: &prep.overlap,
            fock: &fock,
            coefficients: &state.coefficients,
            occupied: state.n_occupied,
            repulsion: &prep.eri,
        },
        Perturbation {
            overlap: &zero,
            fock_explicit: &v,
        },
    )
    .unwrap();
    let alpha = super::super::solve(
        &ctx,
        &fock,
        &state.coefficients,
        state.n_occupied,
        &prep.eri,
        std::slice::from_ref(&v),
        1.,
    )
    .unwrap();
    assert!((-trace_product(&response.density, &v) - alpha.tensor[0][0]).abs() < 2e-9);
    for step in [2e-4, 1e-4] {
        let side = |field| {
            crate::rhf::run(
                &ctx,
                &mol,
                &basis,
                &MdEngine,
                crate::ScfSettings {
                    electric_field: [0., 0., field],
                    ..settings
                },
            )
            .unwrap()
        };
        let fd = soscf::scaled(
            &side(step).density.axpy(-1., &side(-step).density).unwrap(),
            0.5 / step,
        );
        near(&response.density, &fd, 2e-5);
    }
}

#[test]
fn fitted_provider_matches_its_explicit_dense_tensor_for_moving_metric_response() {
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let dense = integrals(4);
    let b = symmetric_matrix(4, 0.13);
    let fitted = Repulsion::Fitted(qemicore_ints::df::Fitted {
        nbf: 4,
        naux: 1,
        naux_offered: 1,
        b: b.as_slice().to_vec(),
    });
    let ds = symmetric_matrix(4, 0.18);
    let df = symmetric_matrix(4, 0.27);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &dense,
    };
    let perturbation = Perturbation {
        overlap: &ds,
        fock_explicit: &df,
    };
    let expected = solve(&ctx, reference, perturbation).unwrap();
    let actual = solve(
        &ctx,
        Reference {
            repulsion: &fitted,
            ..reference
        },
        perturbation,
    )
    .unwrap();
    near(&actual.density, &expected.density, 2e-10);
    near(&actual.fock, &expected.fock, 2e-10);
}

#[test]
fn invalid_references_curvature_memory_and_cancellation_are_refused_without_leaks() {
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let zero = Matrix::zeros(4, 4);
    let df = symmetric_matrix(4, 0.2);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &eri,
    };
    let perturbation = Perturbation {
        overlap: &zero,
        fock_explicit: &df,
    };
    for limit in [
        0,
        output_bytes(4).unwrap(),
        output_bytes(4).unwrap() + open_shell::workspace_bytes(4, 1).unwrap() - 1,
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            solve(&ctx, reference, perturbation).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let result = solve(&ctx, reference, perturbation).unwrap();
    assert_eq!(ctx.memory().used(), output_bytes(4).unwrap());
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    for broken in [
        Matrix::zeros(3, 3),
        soscf::scaled(&c, 2.),
        symmetric_matrix(4, 0.1),
    ] {
        assert!(
            solve(
                &ctx,
                Reference {
                    overlap: &broken,
                    ..reference
                },
                perturbation
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let bad_f = f.axpy(1., &df).unwrap();
    assert!(
        solve(
            &ctx,
            Reference {
                fock: &bad_f,
                ..reference
            },
            perturbation
        )
        .is_err()
    );
    let inverted = soscf::scaled(&f, -1.);
    assert!(
        solve(
            &ctx,
            Reference {
                fock: &inverted,
                ..reference
            },
            perturbation
        )
        .unwrap_err()
        .to_string()
        .contains("curvature")
    );
    assert!(output_bytes(usize::MAX).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        solve(&ctx, reference, perturbation).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_full_and_zero_direction_limits_include_metric_normalization() {
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let zero = Matrix::zeros(4, 4);
    let ds = symmetric_matrix(4, 0.2);
    for occupied in [0, 2, 4] {
        let reference = Reference {
            overlap: &c,
            fock: &f,
            coefficients: &c,
            occupied,
            repulsion: &eri,
        };
        let result = solve(
            &ctx,
            reference,
            Perturbation {
                overlap: &zero,
                fock_explicit: &zero,
            },
        )
        .unwrap();
        near(&result.density, &zero, 1e-15);
        assert_eq!(result.iterations, 0);
        if occupied != 2 {
            let moving = solve(
                &ctx,
                reference,
                Perturbation {
                    overlap: &ds,
                    fock_explicit: &zero,
                },
            )
            .unwrap();
            near(
                &moving.density,
                &soscf::scaled(&ds, if occupied == 0 { 0. } else { -2. }),
                2e-14,
            );
            assert_eq!(moving.iterations, 0);
        }
    }
}

#[test]
fn malformed_derivatives_integrals_and_projected_references_are_rejected() {
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let zero = Matrix::zeros(4, 4);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &eri,
    };
    let perturbation = Perturbation {
        overlap: &zero,
        fock_explicit: &zero,
    };
    let mut nonfinite = zero.clone();
    nonfinite.set(0, 0, f64::NAN);
    let mut asymmetric = zero.clone();
    asymmetric.set(0, 1, 0.1);
    for invalid in [Matrix::zeros(3, 3), nonfinite, asymmetric] {
        assert_eq!(
            solve(
                &ctx,
                reference,
                Perturbation {
                    overlap: &invalid,
                    ..perturbation
                }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            solve(
                &ctx,
                reference,
                Perturbation {
                    fock_explicit: &invalid,
                    ..perturbation
                }
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let projected = Matrix::zeros(4, 3);
    assert!(
        solve(
            &ctx,
            Reference {
                coefficients: &projected,
                ..reference
            },
            perturbation
        )
        .is_err()
    );
    assert!(
        solve(
            &ctx,
            Reference {
                occupied: 5,
                ..reference
            },
            perturbation
        )
        .is_err()
    );
    for broken in [
        Repulsion::Dense(vec![]),
        Repulsion::Dense(vec![f64::NAN; 256]),
    ] {
        assert!(
            solve(
                &ctx,
                Reference {
                    repulsion: &broken,
                    ..reference
                },
                perturbation
            )
            .is_err()
        );
    }
    assert!(output_bytes(0).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

/// A symmetric matrix of two blocks, rows 0–1 and rows 2–3, that no element
/// couples: the picture of two symmetry species. Every coupling element is an
/// exact zero here.
fn blocked(scale: f64) -> Matrix<f64> {
    let mut m = symmetric_matrix(4, scale);
    for i in 0..2 {
        for j in 2..4 {
            m.set(i, j, 0.);
            m.set(j, i, 0.);
        }
    }
    m
}

/// `max |M_ij - M_ji| / max |M_kl|`, by definition and over every pair.
fn asymmetry(m: &Matrix<f64>) -> f64 {
    let mut largest = 0.0_f64;
    let mut defect = 0.0_f64;
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            largest = largest.max(m.get(i, j).abs());
            defect = defect.max((m.get(i, j) - m.get(j, i)).abs());
        }
    }
    defect / largest
}

/// The coupling elements of [`blocked`] filled with noise of `e`, of either
/// sign and unequal on the two sides, as a quadrature leaves them.
fn noisy(scale: f64, e: f64) -> Matrix<f64> {
    let mut m = blocked(scale);
    m.set(0, 2, e);
    m.set(2, 0, -e);
    m.set(1, 3, -e);
    m.set(3, 1, 0.);
    m.set(0, 3, 0.25 * e);
    m.set(3, 0, 0.75 * e);
    m.set(1, 2, -0.5 * e);
    m.set(2, 1, -0.5 * e);
    m
}

#[test]
fn rounding_noise_in_elements_that_vanish_by_symmetry_is_not_an_asymmetry() {
    // Fixed before comparing: noise up to 64 units in the last place of the
    // largest element is admitted at every overall magnitude.
    let ctx = Ctx::new();
    for scale in [1., 0.3, 1e-6, 1e6] {
        let largest = blocked(scale).max_abs();
        symmetric(&ctx, &blocked(scale), 4).unwrap();
        for ulps in [0.5, 1., 8., 64.] {
            let e = ulps * f64::EPSILON * largest;
            let m = noisy(scale, e);
            // Against its own magnitude the pair (+e, -e) differs by twice
            // itself, which is what a purely relative test saw and refused.
            assert!((m.get(0, 2) - m.get(2, 0)).abs() > m.get(0, 2).abs());
            // Against the matrix it is the last bits of the elements that do
            // not vanish.
            let defect = asymmetry(&m);
            assert!(
                (defect - 2. * ulps * f64::EPSILON).abs() < 1e-18,
                "{defect}"
            );
            assert!(defect < SYMMETRY_TOLERANCE / 30.);
            symmetric(&ctx, &m, 4).unwrap();
        }
    }
}

#[test]
fn an_asymmetry_is_judged_against_the_largest_element_wherever_it_sits() {
    let ctx = Ctx::new();
    for scale in [1., 0.3, 1e-6, 1e6] {
        let mut clean = blocked(scale);
        let largest = clean.max_abs();
        // The largest element is off the diagonal, so it has a partner.
        assert_eq!(clean.get(3, 2).abs().to_bits(), largest.to_bits());
        // One element five orders below the largest.
        clean.set(0, 1, 1e-5 * largest);
        clean.set(1, 0, 1e-5 * largest);
        symmetric(&ctx, &clean, 4).unwrap();
        // An element that vanishes by symmetry, the small one and the largest.
        for (i, j) in [(0, 2), (0, 1), (3, 2)] {
            for side in [(i, j), (j, i)] {
                for sign in [1., -1.] {
                    let moved = |relative: f64| {
                        let mut m = clean.clone();
                        m.set(side.0, side.1, m.get(i, j) + sign * relative * largest);
                        m
                    };
                    // A real asymmetry, three orders above the tolerance and
                    // one order above it, is refused in all three places.
                    for relative in [1e-9, 10. * SYMMETRY_TOLERANCE] {
                        let m = moved(relative);
                        assert!(asymmetry(&m) > 5. * SYMMETRY_TOLERANCE);
                        let error = symmetric(&ctx, &m, 4).unwrap_err();
                        assert_eq!(error.code(), "INVALID_INPUT");
                        assert!(error.to_string().contains("symmetric"), "{error}");
                    }
                    // One order below it is admitted in all three: the test
                    // is relative to the matrix, not to the element.
                    let m = moved(0.1 * SYMMETRY_TOLERANCE);
                    let defect = asymmetry(&m);
                    assert!(
                        defect > 0.05 * SYMMETRY_TOLERANCE && defect < 0.2 * SYMMETRY_TOLERANCE
                    );
                    symmetric(&ctx, &m, 4).unwrap();
                }
            }
        }
    }
}

#[test]
fn nonfinite_and_nonconforming_matrices_are_refused_and_a_zero_matrix_is_symmetric() {
    let ctx = Ctx::new();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (i, j) in [(0, 0), (2, 2), (0, 3), (3, 0), (1, 2)] {
            let mut m = blocked(0.3);
            m.set(i, j, value);
            assert_eq!(symmetric(&ctx, &m, 4).unwrap_err().code(), "INVALID_INPUT");
            // The same nonfinite value on both sides is not a symmetric pair.
            m.set(j, i, value);
            assert_eq!(symmetric(&ctx, &m, 4).unwrap_err().code(), "INVALID_INPUT");
        }
    }
    for shape in [(3, 3), (4, 3), (3, 4), (5, 5)] {
        assert_eq!(
            symmetric(&ctx, &Matrix::zeros(shape.0, shape.1), 4)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    // No element to be relative to: exact symmetry is all that is left, and a
    // zero matrix and one far below unit magnitude both have it.
    symmetric(&ctx, &Matrix::zeros(4, 4), 4).unwrap();
    symmetric(&ctx, &blocked(1e-300), 4).unwrap();
    let mut lone = Matrix::zeros(4, 4);
    lone.set(0, 2, 1e-300);
    assert_eq!(
        symmetric(&ctx, &lone, 4).unwrap_err().code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        symmetric(&ctx, &blocked(0.3), 4).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn a_metric_derivative_with_noise_in_its_symmetry_zeros_is_solved_as_the_clean_one() {
    // Fixed before comparing: 2e-7 absolute, central steps 1e-4 and 5e-5, as
    // the first test. The reference is reconverged with the exact zeros.
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let p = density_from_coefficients(&c, 2, 4, 2.);
    let h = f.axpy(-1., &eri.build_g(&ctx, &p).unwrap()).unwrap();
    let dh = symmetric_matrix(4, -0.27);
    let clean = blocked(0.18);
    let ds = noisy(0.18, 8. * f64::EPSILON * clean.max_abs());
    let response = solve(
        &ctx,
        Reference {
            overlap: &c,
            fock: &f,
            coefficients: &c,
            occupied: 2,
            repulsion: &eri,
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: &dh,
        },
    )
    .unwrap();
    for step in [1e-4, 5e-5] {
        let side = |t: f64| {
            reconverge(
                &ctx,
                &c.axpy(t, &clean).unwrap(),
                &h.axpy(t, &dh).unwrap(),
                &eri,
                2,
            )
        };
        let fd = soscf::scaled(&side(step).axpy(-1., &side(-step)).unwrap(), 0.5 / step);
        near(&response.density, &fd, 2e-7);
    }
    drop(response);
    assert_eq!(ctx.memory().used(), 0);
}

/// A derivative that vanishes by symmetry in every element, as a quadrature
/// that does not sum in a symmetric order leaves it: noise of `e`, of either
/// sign and unrelated on the two sides of the diagonal.
fn vanishing(e: f64) -> Matrix<f64> {
    let mut m = Matrix::zeros(4, 4);
    for i in 0..4 {
        for j in 0..4 {
            #[allow(clippy::cast_precision_loss, reason = "small test dimensions")]
            m.set(i, j, e * ((3 * i + 7 * j + 1) as f64).sin());
        }
    }
    m
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn a_derivative_below_the_resolution_of_its_operator_is_taken_as_its_symmetric_part() {
    // Measured on the paired Kohn-Sham route: a gradient-corrected derivative
    // that vanishes by symmetry has elements near 1e-17 and unequal sides,
    // against a Fock matrix of order one.
    let ctx = Ctx::new();
    let resolution = 0.34;
    let mut cases = vec![vanishing(8e-18), vanishing(-3e-18), vanishing(1e-300)];
    // Just off the symmetric geometry: real elements far below the operator,
    // with the same noise on them.
    cases.push(blocked(1e-9).axpy(1., &vanishing(8e-18)).unwrap());
    cases.push(blocked(1e-6).axpy(1., &vanishing(8e-18)).unwrap());
    for original in cases {
        let own = asymmetry(&original);
        assert!(own > SYMMETRY_TOLERANCE, "{own}");
        assert!(own * original.max_abs() < 1e-4 * SYMMETRY_TOLERANCE * resolution);
        // Against itself it is asymmetric, and the solver's test says so.
        assert_eq!(
            symmetric(&ctx, &original, 4).unwrap_err().code(),
            "INVALID_INPUT"
        );
        let mut m = original.clone();
        assert!(symmetrize_unresolved(&ctx, &mut m, 4, resolution).unwrap());
        for i in 0..4 {
            for j in 0..4 {
                let part = 0.5 * (original.get(i, j) + original.get(j, i));
                assert_eq!(m.get(i, j).to_bits(), part.to_bits());
                assert_eq!(m.get(i, j).to_bits(), m.get(j, i).to_bits());
            }
        }
        symmetric(&ctx, &m, 4).unwrap();
        // Symmetric now, it is not touched again.
        let once = bits(&m);
        assert!(!symmetrize_unresolved(&ctx, &mut m, 4, resolution).unwrap());
        assert_eq!(bits(&m), once);
    }
}

#[test]
fn a_matrix_symmetric_to_its_own_scale_is_left_bit_for_bit_at_any_resolution() {
    let ctx = Ctx::new();
    let ulp = f64::EPSILON;
    for original in [
        blocked(0.3),
        noisy(0.3, 8. * ulp * blocked(0.3).max_abs()),
        noisy(1e-6, 64. * ulp * blocked(1e-6).max_abs()),
        // Noise that happens to be the same on both sides, as a local
        // density functional's derivative is.
        blocked(5e-18),
        Matrix::zeros(4, 4),
    ] {
        symmetric(&ctx, &original, 4).unwrap();
        for resolution in [0., 1e-30, 0.34, 1e6, f64::MAX] {
            let mut m = original.clone();
            assert!(!symmetrize_unresolved(&ctx, &mut m, 4, resolution).unwrap());
            assert_eq!(bits(&m), bits(&original));
        }
    }
}

#[test]
fn an_asymmetry_above_both_the_matrix_and_the_resolution_is_refused_and_nothing_is_changed() {
    let ctx = Ctx::new();
    let resolution = 0.34;
    let refused = |original: &Matrix<f64>, resolution: f64| {
        let mut m = original.clone();
        let error = symmetrize_unresolved(&ctx, &mut m, 4, resolution).unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        // It is a Fock derivative that is refused here, under the solver's
        // field, and the message does not call it an overlap.
        let text = error.to_string();
        assert!(text.contains("cphf.directional"), "{text}");
        assert!(!text.contains("overlap"), "{text}");
        assert_eq!(bits(&m), bits(original));
    };
    // A derivative of the operator's own size, wrong at 1e-9 of itself in an
    // element that vanishes by symmetry, in a small one and in its largest.
    let mut clean = blocked(0.25);
    let largest = clean.max_abs();
    clean.set(0, 1, 1e-5 * largest);
    clean.set(1, 0, 1e-5 * largest);
    for (i, j) in [(0, 2), (2, 0), (0, 1), (1, 0), (3, 2), (2, 3)] {
        let mut m = clean.clone();
        m.set(i, j, m.get(i, j) + 1e-9 * largest);
        refused(&m, resolution);
        refused(&m, 0.);
    }
    // Below the matrix's own scale the resolution is the measure, an order
    // either side of the tolerance.
    for relative in [10., 1e3, 1e9] {
        let mut m = vanishing(8e-18);
        m.set(
            0,
            3,
            m.get(3, 0) + relative * SYMMETRY_TOLERANCE * resolution,
        );
        assert!(asymmetry(&m) * m.max_abs() > 5. * SYMMETRY_TOLERANCE * resolution);
        refused(&m, resolution);
    }
    let mut m = vanishing(8e-18);
    m.set(0, 3, m.get(3, 0) + 0.1 * SYMMETRY_TOLERANCE * resolution);
    assert!(symmetrize_unresolved(&ctx, &mut m, 4, resolution).unwrap());
    symmetric(&ctx, &m, 4).unwrap();
    // With nothing to resolve it against, noise is an asymmetry.
    refused(&vanishing(8e-18), 0.);
    refused(&vanishing(8e-18), 1e-9);
    for resolution in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.34] {
        refused(&vanishing(8e-18), resolution);
        // Even where the matrix needs no resolution at all.
        refused(&blocked(0.3), resolution);
    }
    for value in [f64::NAN, f64::INFINITY] {
        let mut m = vanishing(8e-18);
        m.set(2, 1, value);
        refused(&m, resolution);
    }
    let mut short = Matrix::zeros(3, 3);
    let error = symmetrize_unresolved(&ctx, &mut short, 4, resolution).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error
            .to_string()
            .contains("cphf.directional: nonconforming explicit Fock derivative"),
        "{error}"
    );
    // An asymmetric one says what was measured against what.
    let mut m = vanishing(8e-18);
    let error = symmetrize_unresolved(&ctx, &mut m, 4, 0.).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("symmetric to the resolution of its operator"),
        "{error}"
    );
    // The metric's own test keeps its own words.
    let error = symmetric(&ctx, &vanishing(8e-18), 4).unwrap_err();
    assert!(error.to_string().contains("overlap metric"), "{error}");
    ctx.cancel_token().cancel();
    let mut m = vanishing(8e-18);
    assert_eq!(
        symmetrize_unresolved(&ctx, &mut m, 4, resolution)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(bits(&m), bits(&vanishing(8e-18)));
}

#[test]
fn a_vanishing_explicit_derivative_is_refused_raw_and_gives_no_response_once_resolved() {
    // The limit is analytic: a perturbation that vanishes moves nothing. The
    // solver measures a perturbation against itself, so the noise has to be
    // brought to its symmetric part before it is handed over.
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let zero = Matrix::zeros(4, 4);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &eri,
    };
    let mut explicit = vanishing(8e-18);
    assert_eq!(
        solve(
            &ctx,
            reference,
            Perturbation {
                overlap: &zero,
                fock_explicit: &explicit,
            },
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert!(symmetrize_unresolved(&ctx, &mut explicit, 4, f.max_abs()).unwrap());
    let response = solve(
        &ctx,
        reference,
        Perturbation {
            overlap: &zero,
            fock_explicit: &explicit,
        },
    )
    .unwrap();
    // 8e-18 over gaps of 1.7 Ha, through a response of order-one condition.
    near(&response.density, &zero, 1e-15);
    near(&response.coefficients, &zero, 1e-15);
    drop(response);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_term_symmetric_to_its_own_scale_leaves_a_cancelling_sum_that_is_not() {
    // Fixed before comparing: 2e-7 absolute against the reconverged density at
    // central steps 1e-4 and 5e-5, as the first test, and 5e-12 against the
    // response to the same sum built without the noise.
    //
    // The explicit Fock derivative is a sum of an integral term and a
    // functional term that largely cancel. The functional term carries noise
    // just under the tolerance of its own largest element, so it is left as it
    // is; the sum, thirty times smaller, is then asymmetric to its own.
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    let f = fock();
    let eri = integrals(4);
    let p = density_from_coefficients(&c, 2, 4, 2.);
    let h = f.axpy(-1., &eri.build_g(&ctx, &p).unwrap()).unwrap();
    let zero = Matrix::zeros(4, 4);
    let resolution = f.max_abs();
    let large = symmetric_matrix(4, 0.9);
    let net = symmetric_matrix(4, -0.027);
    let integral = net.axpy(-1., &large).unwrap();
    let functional = large.axpy(1., &vanishing(2e-13)).unwrap();
    // Each term alone needs nothing: the integral term is symmetric to the
    // bit, the functional one to its own scale.
    assert_eq!(asymmetry(&integral).to_bits(), 0_f64.to_bits());
    let own = asymmetry(&functional);
    assert!(
        own > 0.1 * SYMMETRY_TOLERANCE && own < 0.9 * SYMMETRY_TOLERANCE,
        "{own}"
    );
    symmetric(&ctx, &functional, 4).unwrap();
    let mut kept = functional.clone();
    assert!(!symmetrize_unresolved(&ctx, &mut kept, 4, resolution).unwrap());
    assert_eq!(bits(&kept), bits(&functional));
    // The sum carries the same absolute asymmetry on a smaller largest
    // element: over the tolerance of its own scale, under that of the Fock
    // matrix it is the derivative of.
    let mut sum = integral.axpy(1., &functional).unwrap();
    assert!(sum.max_abs() < 0.04 * functional.max_abs());
    let defect = asymmetry(&sum);
    assert!(defect > 5. * SYMMETRY_TOLERANCE, "{defect}");
    assert!(defect * sum.max_abs() < 0.9 * SYMMETRY_TOLERANCE * resolution);
    let reference = Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 2,
        repulsion: &eri,
    };
    let solved = |explicit: &Matrix<f64>| {
        solve(
            &ctx,
            reference,
            Perturbation {
                overlap: &zero,
                fock_explicit: explicit,
            },
        )
    };
    // Handed over as assembled it is refused, by the solver's own test of a
    // perturbation against itself and under that test's field.
    let error = solved(&sum).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error
            .to_string()
            .contains("cphf.open_shell: Fock matrices and perturbations must be symmetric"),
        "{error}"
    );
    let assembled = sum.clone();
    assert!(symmetrize_unresolved(&ctx, &mut sum, 4, resolution).unwrap());
    for i in 0..4 {
        for j in 0..4 {
            let part = 0.5 * (assembled.get(i, j) + assembled.get(j, i));
            assert_eq!(sum.get(i, j).to_bits(), part.to_bits());
        }
    }
    let response = solved(&sum).unwrap();
    // The reference never sees the noise or the cancelling pair: the core
    // Hamiltonian moves by the net derivative and the density is reconverged.
    for step in [1e-4, 5e-5] {
        let side = |t: f64| reconverge(&ctx, &c, &h.axpy(t, &net).unwrap(), &eri, 2);
        let fd = soscf::scaled(&side(step).axpy(-1., &side(-step)).unwrap(), 0.5 / step);
        near(&response.density, &fd, 2e-7);
        // The response is not a zero the comparison would pass trivially.
        assert!(fd.max_abs() > 5e-3, "{}", fd.max_abs());
    }
    let clean = solved(&net).unwrap();
    near(&response.density, &clean.density, 5e-12);
    near(&response.coefficients, &clean.coefficients, 5e-12);
    drop(response);
    drop(clean);
    assert_eq!(ctx.memory().used(), 0);
}
