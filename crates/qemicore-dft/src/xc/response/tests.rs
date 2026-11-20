use super::*;
use crate::basis_eval::BasisValues;
use crate::functional::{Functional, b3lyp, lda, mixture::Mixture, pbe};
use crate::grid::{GridSettings, MolecularGrid};
use qemicore_basis::BasisSet;
use qemicore_mol::{Atom, Molecule, Point};

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.7, 0.1, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.7, -0.1, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn integrator(functional: Box<dyn Functional>) -> XcIntegrator {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
    XcIntegrator::new(&ctx, functional, grid, &basis).unwrap()
}

fn functionals() -> Vec<Box<dyn Functional>> {
    vec![
        Box::new(lda::Slater),
        Box::new(lda::VwnCorrelation),
        Box::new(lda::Pw92Correlation),
        Box::new(lda::Svwn),
        Box::new(b3lyp::B88Gradient),
        Box::new(b3lyp::B88),
        Box::new(b3lyp::Lyp),
        Box::new(b3lyp::B3lyp),
        Box::new(pbe::PbeExchange),
        Box::new(pbe::PbeCorrelation),
        Box::new(pbe::Pbe),
        Box::new(pbe::Pbe0),
        Box::new(pbe::PbeExchangeGradient),
        Box::new(pbe::PbeExchangeVwn),
        Box::new(
            Mixture::new(
                "test",
                0.2,
                &[(0.8, "slater"), (0.19, "vwn5"), (0.81, "lyp")],
            )
            .unwrap(),
        ),
    ]
}

fn matrices(n: usize) -> [Matrix<f64>; 4] {
    let mut matrices = std::array::from_fn(|_| Matrix::zeros(n, n));
    for i in 0..n {
        matrices[0].set(i, i, 0.7 + 0.1 * i as f64);
        matrices[1].set(i, i, 0.3 + 0.07 * i as f64);
        for j in 0..n {
            matrices[2].set(i, j, 0.04 * ((i + j + 1) as f64).sin());
            matrices[3].set(i, j, -0.03 * ((i + j + 2) as f64).cos());
        }
    }
    matrices
}

fn close(a: f64, b: f64, relative: f64, absolute: f64, label: &str) {
    assert!(
        (a - b).abs() <= absolute + relative * a.abs().max(b.abs()),
        "{label}: {a:.16e} versus {b:.16e}"
    );
}

fn bits(a: &XcPotential, b: &XcPotential) {
    for (a, b) in [(a.alpha(), b.alpha()), (a.beta(), b.beta())] {
        assert_eq!(
            a.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn native_ao_actions_match_independent_potential_differences() {
    // Gates fixed before the first run. Real Gaussian values and a molecular
    // grid exercise density contraction, both GGA product terms and assembly.
    for functional in functionals() {
        let integrator = integrator(functional);
        let [a, b, da, db] = matrices(integrator.functions());
        let ctx = Ctx::new();
        let action = integrator.response(&ctx, [&a, &b], [&da, &db]).unwrap();
        let h = 1e-3;
        let samples = [-2.0, -1.0, 1.0, 2.0].map(|x| {
            integrator
                .evaluate(
                    &ctx,
                    &a.axpy(x * h, &da).unwrap(),
                    &b.axpy(x * h, &db).unwrap(),
                )
                .unwrap()
        });
        for spin in 0..2 {
            let get = |v: &XcPotential| {
                if spin == 0 {
                    v.alpha().as_slice().to_vec()
                } else {
                    v.beta().as_slice().to_vec()
                }
            };
            let s = samples.each_ref().map(|v| get(&v.potential));
            let got = get(&action);
            for i in 0..got.len() {
                let numeric = (8.0 * (s[2][i] - s[1][i]) - (s[3][i] - s[0][i])) / (12.0 * h);
                close(got[i], numeric, 3e-6, 3e-9, integrator.name());
            }
        }
        assert!(action.alpha().is_symmetric(1e-13));
        assert!(action.beta().is_symmetric(1e-13));
    }
}

#[test]
fn ao_actions_are_linear_reciprocal_and_spin_covariant() {
    for functional in functionals() {
        let integrator = integrator(functional);
        let ctx = Ctx::new();
        let [a, b, da, db] = matrices(integrator.functions());
        let x = integrator.response(&ctx, [&a, &b], [&da, &db]).unwrap();
        let y = integrator.response(&ctx, [&a, &b], [&db, &da]).unwrap();
        let ca = da.axpy(0.4, &db).unwrap();
        let cb = db.axpy(0.4, &da).unwrap();
        let combined = integrator.response(&ctx, [&a, &b], [&ca, &cb]).unwrap();
        for (c, x, y) in [
            (combined.alpha(), x.alpha(), y.alpha()),
            (combined.beta(), x.beta(), y.beta()),
        ] {
            for i in 0..c.as_slice().len() {
                close(
                    c.as_slice()[i],
                    x.as_slice()[i] + 0.4 * y.as_slice()[i],
                    2e-10,
                    2e-12,
                    integrator.name(),
                );
            }
        }
        let contract = |p: &Matrix<f64>, v: &Matrix<f64>| {
            p.as_slice()
                .iter()
                .zip(v.as_slice())
                .map(|(p, v)| p * v)
                .sum::<f64>()
        };
        close(
            contract(&db, x.alpha()) + contract(&da, x.beta()),
            contract(&da, y.alpha()) + contract(&db, y.beta()),
            2e-9,
            2e-12,
            integrator.name(),
        );
        let swapped = integrator.response(&ctx, [&b, &a], [&db, &da]).unwrap();
        for (s, t) in [(swapped.alpha(), x.beta()), (swapped.beta(), x.alpha())] {
            for (s, t) in s.as_slice().iter().zip(t.as_slice()) {
                close(*s, *t, 2e-10, 2e-12, integrator.name());
            }
        }
    }
}

#[test]
fn closed_path_and_thread_counts_preserve_bits() {
    for functional in [
        Box::new(lda::Svwn) as Box<dyn Functional>,
        Box::new(pbe::Pbe0),
        Box::new(b3lyp::B3lyp),
    ] {
        let integrator = integrator(functional);
        let [a, b, da, db] = matrices(integrator.functions());
        let ctx = Ctx::new();
        let open = integrator.response(&ctx, [&a, &a], [&da, &da]).unwrap();
        let closed = integrator.response_closed(&ctx, &a, &da).unwrap();
        assert!(matches!(closed, XcPotential::Same(_)));
        // The shortcut promises the general path's alpha bits. Independent
        // alpha/beta derivative formulas can differ by rounding even when
        // the physical spin channels coincide; that is spin covariance,
        // not the thread-count determinism contract.
        bits(&XcPotential::Same(open.alpha().clone()), &closed);
        for (alpha, beta) in open.alpha().as_slice().iter().zip(open.beta().as_slice()) {
            close(*alpha, *beta, 2e-13, 2e-15, integrator.name());
        }
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| integrator.response(&ctx, [&a, &b], [&da, &db]).unwrap())
        };
        let serial = run(1);
        for count in [2, 8] {
            bits(&serial, &run(count));
        }
    }
}

// A one-point manufactured basis pins zero-gradient and nodal geometry without
// relying on a molecular grid to happen to contain a stationary density point.
fn point_integrator(
    functional: Box<dyn Functional>,
    phi: Vec<f64>,
    gradients: Vec<f64>,
) -> XcIntegrator {
    let mol = molecule();
    let mut grid = MolecularGrid::build(
        &Ctx::new(),
        &mol,
        GridSettings {
            radial: 1,
            angular_degree: 5,
            prune: false,
        },
    )
    .unwrap();
    grid.points.truncate(1);
    grid.weights = vec![0.7];
    grid.owners.truncate(1);
    grid.unpartitioned.truncate(1);
    let nbf = phi.len();
    let reads_gradient = functional.needs_gradient();
    XcIntegrator::from_table(
        functional,
        grid,
        BasisValues {
            values: phi,
            gradients: Some(gradients),
            nbf,
            points: 1,
        },
        reads_gradient,
    )
}

#[test]
fn uniform_density_retains_the_gradient_vector_variation() {
    for functional in [
        Box::new(b3lyp::B88) as Box<dyn Functional>,
        Box::new(pbe::Pbe),
        Box::new(b3lyp::Lyp),
    ] {
        let integrator = point_integrator(
            functional,
            vec![1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, -0.5, 0.2],
        );
        let mut a = Matrix::zeros(2, 2);
        a.set(0, 0, 0.6);
        a.set(1, 1, 0.2);
        let b = a.axpy(-0.3, &a).unwrap();
        let mut da = Matrix::zeros(2, 2);
        da.set(0, 1, 0.03);
        da.set(1, 0, 0.03);
        let db = da.axpy(-1.4, &da).unwrap();
        let ctx = Ctx::new();
        let action = integrator.response(&ctx, [&a, &b], [&da, &db]).unwrap();
        assert!(action.alpha().get(0, 1).abs() > 1e-6);
        for h in [1e-3, 5e-4] {
            let plus = integrator
                .evaluate(&ctx, &a.axpy(h, &da).unwrap(), &b.axpy(h, &db).unwrap())
                .unwrap();
            let minus = integrator
                .evaluate(&ctx, &a.axpy(-h, &da).unwrap(), &b.axpy(-h, &db).unwrap())
                .unwrap();
            for (analytic, plus, minus) in [
                (
                    action.alpha(),
                    plus.potential.alpha(),
                    minus.potential.alpha(),
                ),
                (action.beta(), plus.potential.beta(), minus.potential.beta()),
            ] {
                for i in 0..4 {
                    close(
                        analytic.as_slice()[i],
                        (plus.as_slice()[i] - minus.as_slice()[i]) / (2.0 * h),
                        2e-6,
                        2e-10,
                        integrator.name(),
                    );
                }
            }
        }
    }
}

#[test]
fn matrix_validation_and_reservation_cleanup() {
    let integrator = integrator(Box::new(pbe::Pbe));
    let [a, b, da, db] = matrices(integrator.functions());
    let bytes = integrator.response_workspace_bytes(false).unwrap();
    let small = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        integrator.response(&small, [&a, &b], [&da, &db]),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(small.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    integrator.response(&exact, [&a, &b], [&da, &db]).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let wrong = Matrix::zeros(1, 1);
    assert!(matches!(
        integrator.response(&exact, [&wrong, &b], [&da, &db]),
        Err(QError::InvalidInput { .. })
    ));
    for bad in [f64::NAN, f64::INFINITY] {
        let mut bad_matrix = da.clone();
        bad_matrix.set(0, 0, bad);
        assert!(matches!(
            integrator.response(&exact, [&a, &b], [&bad_matrix, &db]),
            Err(QError::InvalidInput { .. })
        ));
    }
    let mut nonsymmetric = da.clone();
    nonsymmetric.set(0, 1, 2.0);
    assert!(matches!(
        integrator.response(&exact, [&a, &b], [&nonsymmetric, &db]),
        Err(QError::InvalidInput { .. })
    ));
    let negative = a.axpy(-2.0, &a).unwrap();
    assert!(matches!(
        integrator.response(&exact, [&negative, &b], [&da, &db]),
        Err(QError::InvalidInput { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert!(matches!(
        integrator.response(&exact, [&a, &b], [&da, &db]),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn cancelled_during_kernel_evaluation_releases_workspace() {
    struct Cancelling(Ctx);
    impl Functional for Cancelling {
        fn name(&self) -> &'static str {
            "cancelling"
        }
        fn evaluate(&self, d: &Density) -> crate::functional::Value {
            lda::Slater.evaluate(d)
        }
        fn linearize(
            &self,
            d: &Density,
            delta: &Density,
        ) -> Result<crate::functional::kernel::LinearizedValue> {
            self.0.cancel_token().cancel();
            lda::Slater.linearize(d, delta)
        }
    }
    let ctx = Ctx::new();
    let integrator = integrator(Box::new(Cancelling(ctx.clone())));
    let [a, b, da, db] = matrices(integrator.functions());
    assert!(matches!(
        integrator.response(&ctx, [&a, &b], [&da, &db]),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn slater_ao_action_matches_closed_form_and_empty_spin_limit() {
    let integrator = point_integrator(Box::new(lda::Slater), vec![1.0, 0.3], vec![0.0; 6]);
    let [a, _, da, _] = matrices(2);
    let zero = Matrix::zeros(2, 2);
    let action = integrator
        .response(&Ctx::new(), [&a, &zero], [&da, &zero])
        .unwrap();
    let phi = [1.0, 0.3];
    let mut rho = 0.0;
    let mut drho = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            rho += a.get(i, j) * phi[i] * phi[j];
            drho += da.get(i, j) * phi[i] * phi[j];
        }
    }
    let coefficient = -(6.0 / std::f64::consts::PI).cbrt() / 3.0 * rho.powf(-2.0 / 3.0) * drho;
    for i in 0..2 {
        for j in 0..2 {
            close(
                action.alpha().get(i, j),
                0.7 * coefficient * phi[i] * phi[j],
                2e-14,
                1e-16,
                "Slater AO closed form",
            );
            assert_eq!(action.beta().get(i, j).abs().to_bits(), 0.0_f64.to_bits());
        }
    }
    let result = integrator
        .response(&Ctx::new(), [&a, &zero], [&zero, &zero])
        .unwrap();
    assert_eq!(result.alpha().max_abs().to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.beta().max_abs().to_bits(), 0.0_f64.to_bits());
    assert!(matches!(
        integrator.response(&Ctx::new(), [&a, &zero], [&zero, &a]),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn nodal_cross_gradient_action_matches_physical_orbital_rotation() {
    let integrator = point_integrator(
        Box::new(b3lyp::Lyp),
        vec![1.0, 0.0],
        vec![0.3, -0.2, 0.1, 0.7, 0.4, -0.2],
    );
    let mut a = Matrix::zeros(2, 2);
    a.set(1, 1, 0.6);
    let mut b = Matrix::zeros(2, 2);
    b.set(0, 0, 0.4);
    b.set(1, 1, 0.2);
    let mut da = Matrix::zeros(2, 2);
    da.set(0, 1, 0.6);
    da.set(1, 0, 0.6);
    let zero = Matrix::zeros(2, 2);
    let ctx = Ctx::new();
    let action = integrator.response(&ctx, [&a, &b], [&da, &zero]).unwrap();
    assert!(action.alpha().max_abs() > 1e-5);
    for h in [1e-4_f64, 5e-5] {
        let samples = [-h, h].map(|angle| {
            let c = [angle.sin(), angle.cos()];
            let mut p = Matrix::zeros(2, 2);
            for i in 0..2 {
                for j in 0..2 {
                    p.set(i, j, 0.6 * c[i] * c[j]);
                }
            }
            integrator.evaluate(&ctx, &p, &b).unwrap()
        });
        for (got, minus, plus) in [
            (
                action.alpha(),
                samples[0].potential.alpha(),
                samples[1].potential.alpha(),
            ),
            (
                action.beta(),
                samples[0].potential.beta(),
                samples[1].potential.beta(),
            ),
        ] {
            for i in 0..4 {
                close(
                    got.as_slice()[i],
                    (plus.as_slice()[i] - minus.as_slice()[i]) / (2.0 * h),
                    2e-6,
                    2e-9,
                    "nodal LYP orbital rotation",
                );
            }
        }
    }
}

#[test]
fn unsupported_and_nonfinite_kernels_fail_without_leaking_budget() {
    struct Unsupported;
    impl Functional for Unsupported {
        fn name(&self) -> &'static str {
            "Slater"
        }
        fn evaluate(&self, d: &Density) -> crate::functional::Value {
            lda::Slater.evaluate(d)
        }
    }
    struct Huge;
    impl Functional for Huge {
        fn name(&self) -> &'static str {
            "huge"
        }
        fn evaluate(&self, _: &Density) -> crate::functional::Value {
            crate::functional::Value::default()
        }
        fn linearize(
            &self,
            _: &Density,
            _: &Density,
        ) -> Result<crate::functional::kernel::LinearizedValue> {
            Ok(crate::functional::kernel::LinearizedValue {
                change: crate::functional::Value {
                    v_rho_alpha: f64::MAX,
                    ..crate::functional::Value::default()
                },
                ..crate::functional::kernel::LinearizedValue::default()
            })
        }
    }
    let ctx = Ctx::new();
    let unsupported = integrator(Box::new(Unsupported));
    let [a, b, da, db] = matrices(unsupported.functions());
    assert!(matches!(
        unsupported.response(&ctx, [&a, &b], [&da, &db]),
        Err(QError::Unsupported { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    let huge = point_integrator(Box::new(Huge), vec![2.0, 1.0], vec![0.0; 6]);
    let [a, b, da, db] = matrices(2);
    assert!(matches!(
        huge.response(&ctx, [&a, &b], [&da, &db]),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contribution_bridge_preserves_per_spin_conventions() {
    use crate::contribution::XcContribution;
    use qemicore_scf::fock::{Density as FockDensity, FockContribution};
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let contribution = XcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(pbe::Pbe0),
        GridSettings::coarse(),
    )
    .unwrap();
    let [a, b, da, db] = matrices(basis.n_functions());
    let bytes = contribution.response_workspace_bytes().unwrap();
    let limited = ctx.with_memory_limit(bytes);
    let action = contribution
        .response(&limited, [&a, &b], [&da, &db])
        .unwrap();
    let h = 1e-4;
    let plus_a = a.axpy(h, &da).unwrap();
    let plus_b = b.axpy(h, &db).unwrap();
    let minus_a = a.axpy(-h, &da).unwrap();
    let minus_b = b.axpy(-h, &db).unwrap();
    let plus = contribution
        .evaluate(
            &limited,
            &FockDensity::Unrestricted {
                alpha: &plus_a,
                beta: &plus_b,
            },
        )
        .unwrap()
        .fock
        .unwrap();
    let minus = contribution
        .evaluate(
            &limited,
            &FockDensity::Unrestricted {
                alpha: &minus_a,
                beta: &minus_b,
            },
        )
        .unwrap()
        .fock
        .unwrap();
    if let (
        qemicore_scf::fock::Contribution::Unrestricted {
            alpha: pa,
            beta: pb,
        },
        qemicore_scf::fock::Contribution::Unrestricted {
            alpha: ma,
            beta: mb,
        },
    ) = (plus, minus)
    {
        for (got, plus, minus) in [(action.alpha(), pa, ma), (action.beta(), pb, mb)] {
            for i in 0..got.as_slice().len() {
                close(
                    got.as_slice()[i],
                    (plus.as_slice()[i] - minus.as_slice()[i]) / (2.0 * h),
                    3e-6,
                    3e-9,
                    "contribution bridge",
                );
            }
        }
    } else {
        panic!("expected separate spin potentials");
    }
    assert_eq!(limited.memory().used(), 0);
}

fn rotated_density(channel: &qemicore_scf::uhf::SpinChannel, angle: f64) -> Matrix<f64> {
    let c = &channel.coefficients;
    let occupied = channel.n_occupied - 1;
    let virtual_ = channel.n_occupied;
    let n = c.rows();
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut value = 0.0;
            for k in 0..occupied {
                value += c.get(i, k) * c.get(j, k);
            }
            value += (angle.cos() * c.get(i, occupied) + angle.sin() * c.get(i, virtual_))
                * (angle.cos() * c.get(j, occupied) + angle.sin() * c.get(j, virtual_));
            p.set(i, j, value);
        }
    }
    p
}

fn orbital_direction(channel: &qemicore_scf::uhf::SpinChannel) -> Matrix<f64> {
    let c = &channel.coefficients;
    let n = c.rows();
    let mut p = Matrix::zeros(n, n);
    let occupied = channel.n_occupied - 1;
    let virtual_ = channel.n_occupied;
    for i in 0..n {
        for j in 0..n {
            p.set(
                i,
                j,
                c.get(i, occupied) * c.get(j, virtual_) + c.get(i, virtual_) * c.get(j, occupied),
            );
        }
    }
    p
}

fn orbital_difference_error(
    action: &XcPotential,
    samples: &[qemicore_scf::fock::Contribution; 4],
    h: f64,
) -> f64 {
    let mut error = 0.0_f64;
    for spin in 0..2 {
        let got = if spin == 0 {
            action.alpha()
        } else {
            action.beta()
        };
        let s = samples.each_ref().map(|sample| {
            if spin == 0 {
                sample.alpha().as_slice()
            } else {
                sample.beta().as_slice()
            }
        });
        for (i, &a) in got.as_slice().iter().enumerate() {
            let b = (8.0 * (s[2][i] - s[1][i]) - (s[3][i] - s[0][i])) / (12.0 * h);
            error = error.max((a - b).abs() / (2e-7 + 2e-5 * a.abs().max(b.abs())));
        }
    }
    error
}

#[test]
fn converged_uks_orbital_direction_matches_rotated_density_potentials() {
    use crate::contribution::XcContribution;
    use qemicore_ints::MdEngine;
    use qemicore_scf::fock::{Density as FockDensity, FockContribution};
    use qemicore_scf::{rhf::ScfSettings, stability::StabilityMode, uhf};

    let mol = Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.2, -0.1, 3.0)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let ctx = Ctx::new();
    for functional in [
        Box::new(pbe::Pbe0) as Box<dyn Functional>,
        Box::new(b3lyp::B3lyp),
    ] {
        let contribution =
            XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::coarse()).unwrap();
        let mut settings = ScfSettings {
            convergence: 1e-10,
            max_iterations: 200,
            ..ScfSettings::default()
        };
        settings.stability.mode = StabilityMode::Off;
        let reference = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &MdEngine::new(),
            settings,
            Some(&contribution),
        )
        .unwrap();
        let channels = [&reference.alpha, &reference.beta];
        let reference_densities = channels.map(|channel| rotated_density(channel, 0.0));
        for (density, channel) in reference_densities.iter().zip(channels) {
            let difference = density.axpy(-1.0, &channel.density).unwrap().max_abs();
            assert!(
                difference < 1e-8,
                "reference orbital/density difference {difference:e}"
            );
        }
        let direction = channels.map(orbital_direction);
        let action = contribution
            .response(
                &ctx,
                [&reference_densities[0], &reference_densities[1]],
                [&direction[0], &direction[1]],
            )
            .unwrap();
        // These near-polarized grid tails have a narrow resolvable interval:
        // larger rotations do not resolve their sharply varying response. Two independent
        // five-point stencils resolve the derivative without changing its
        // original 2e-5 relative plus 2e-7 absolute acceptance gate.
        let errors = [1e-7_f64, 5e-8].map(|h| {
            let samples = [-2.0 * h, -h, h, 2.0 * h].map(|angle| {
                let densities = channels.map(|channel| rotated_density(channel, angle));
                // Same contribution/grid, but the old ordinary SCF Fock path.
                contribution
                    .evaluate(
                        &ctx,
                        &FockDensity::Unrestricted {
                            alpha: &densities[0],
                            beta: &densities[1],
                        },
                    )
                    .unwrap()
                    .fock
                    .unwrap()
            });
            orbital_difference_error(&action, &samples, h)
        });
        assert!(
            errors.iter().all(|error| *error <= 1.0),
            "{}: {errors:?}",
            contribution.name()
        );
    }
}
