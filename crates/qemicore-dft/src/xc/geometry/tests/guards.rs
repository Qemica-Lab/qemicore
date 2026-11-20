use super::*;

#[test]
fn constructor_and_response_admission_are_exact_and_release() {
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let grid = custom_grid(&mol);
    let retained = Integrator::storage_bytes(&grid, basis.n_functions(), true).unwrap();
    let build_peak =
        Integrator::construction_workspace_bytes(&grid, basis.n_functions(), true).unwrap();
    let short = Ctx::new().with_memory_limit(build_peak - 1);
    assert!(matches!(
        Integrator::new(&short, Box::new(pbe::Pbe), grid.clone(), &basis),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(build_peak);
    let prepared = Integrator::new(&exact, Box::new(pbe::Pbe), grid, &basis).unwrap();
    assert_eq!(exact.memory().used(), retained);
    let p = densities(basis.n_functions());
    let peak = prepared.workspace_bytes(false).unwrap();
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert!(matches!(
        prepared.response(&short, [&p[0], &p[1]], &direction()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let output_ctx = Ctx::new().with_memory_limit(peak);
    let result = prepared
        .response(&output_ctx, [&p[0], &p[1]], &direction())
        .unwrap();
    assert_eq!(
        output_ctx.memory().used(),
        prepared.output_bytes(false).unwrap()
    );
    drop(result);
    assert_eq!(output_ctx.memory().used(), 0);
    drop(prepared);
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn malformed_geometry_density_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let grid = custom_grid(&mol);
    for case in 0..7 {
        let mut g = grid.clone();
        let mut b = basis.clone();
        match case {
            0 => {
                g.weights.pop();
            }
            1 => g.owners[0] = 2,
            2 => g.points[0].x = f64::NAN,
            3 => g.weights[0] *= 1.01,
            4 => b.shells[0].center.x += 0.1,
            5 => b.shells[0].atom = 1,
            6 => b.shells[0].exponents[0] = f64::NAN,
            _ => unreachable!(),
        }
        assert!(
            matches!(
                Integrator::new(&ctx, Box::new(pbe::Pbe), g, &b),
                Err(QError::InvalidInput { .. })
            ),
            "case {case}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let prepared = Integrator::new(&ctx, Box::new(pbe::Pbe), grid.clone(), &basis).unwrap();
    let before = ctx.memory().used();
    let p = densities(basis.n_functions());
    let mut u = direction();
    u[0][0] = Length::bohr(f64::NAN);
    assert!(matches!(
        prepared.response(&ctx, [&p[0], &p[1]], &u),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        prepared.response(&ctx, [&p[0], &p[1]], &[]),
        Err(QError::InvalidInput { .. })
    ));
    let mut bad = p[0].clone();
    bad.set(0, 1, 2.0);
    assert!(matches!(
        prepared.response(&ctx, [&bad, &p[1]], &direction()),
        Err(QError::InvalidInput { .. })
    ));
    bad = p[0].axpy(-2.0, &p[0]).unwrap();
    assert!(matches!(
        prepared.response(&ctx, [&bad, &p[1]], &direction()),
        Err(QError::InvalidInput { .. })
    ));
    assert_eq!(ctx.memory().used(), before);
    let cancelled = Ctx::new().with_memory_limit(0);
    cancelled.cancel_token().cancel();
    assert!(matches!(
        prepared.response(&cancelled, [&p[0], &p[1]], &direction()),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        Integrator::new(&cancelled, Box::new(pbe::Pbe), grid, &basis),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn prepared_becke_direction_matches_coordinate_derivatives() {
    let mol = molecule();
    let partition = becke::Partition::new(&mol);
    let u = direction().map(|v| v.map(Length::as_bohr));
    let prepared = becke::Direction::new(&partition, &u);
    let mut scratch = becke::DirectionScratch::new(u.len());
    for p in [Point::bohr(0.2, -0.3, 0.4), Point::bohr(1.0, 0.5, -0.7)] {
        let mut sum = 0.0;
        for owner in 0..2 {
            let (value, derivatives) = partition.weight_derivatives(owner, p);
            let expected: f64 = derivatives
                .iter()
                .zip(u)
                .map(|(d, v)| d.iter().zip(v).map(|(a, b)| a * b).sum::<f64>())
                .sum();
            let got = prepared.weight(owner, p, &mut scratch);
            assert_eq!(got.value.to_bits(), value.to_bits());
            assert!((got.derivative - expected).abs() < 2e-13);
            sum += got.value;
        }
        assert!((sum - 1.0).abs() < 2e-15);
    }
}

#[test]
fn large_tables_remain_charged_and_invalid_arithmetic_cleans_up() {
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let mut grid = custom_grid(&mol);
    grid.points = vec![grid.points[0]; 24000];
    grid.owners = vec![grid.owners[0]; 24000];
    grid.weights = vec![grid.weights[0]; 24000];
    grid.unpartitioned = vec![grid.unpartitioned[0]; 24000];
    let storage = Integrator::storage_bytes(&grid, basis.n_functions(), true).unwrap();
    assert!(storage > 3 * MemoryBudget::THRESHOLD);
    let peak = Integrator::construction_workspace_bytes(&grid, basis.n_functions(), true).unwrap();
    assert!(peak > storage + MemoryBudget::THRESHOLD);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert!(matches!(
        Integrator::new(&short, Box::new(pbe::Pbe), grid.clone(), &basis),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(peak);
    let large = Integrator::new(&exact, Box::new(pbe::Pbe), grid.clone(), &basis).unwrap();
    assert_eq!(exact.memory().used(), storage);
    drop(large);
    assert_eq!(exact.memory().used(), 0);
    let prepared = Integrator::new(&ctx, Box::new(pbe::Pbe), grid, &basis).unwrap();
    assert_eq!(ctx.memory().used(), storage);
    let p = densities(basis.n_functions());
    let huge = [[Length::bohr(f64::MAX); 3], [Length::bohr(-f64::MAX); 3]];
    assert!(matches!(
        prepared.response(&ctx, [&p[0], &p[1]], &huge),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(ctx.memory().used(), storage);
    drop(prepared);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_kernel_cancellation_releases_direction_storage() {
    use crate::functional::{Density, Value, kernel::LinearizedValue};
    struct CancelOnKernel(Ctx);
    impl Functional for CancelOnKernel {
        fn name(&self) -> &'static str {
            "cancel-on-kernel"
        }
        fn evaluate(&self, d: &Density) -> Value {
            lda::Slater.evaluate(d)
        }
        fn linearize(&self, d: &Density, direction: &Density) -> Result<LinearizedValue> {
            self.0.cancel_token().cancel();
            lda::Slater.linearize(d, direction)
        }
    }
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let prepared = Integrator::new(
        &ctx,
        Box::new(CancelOnKernel(ctx.clone())),
        custom_grid(&mol),
        &basis,
    )
    .unwrap();
    let before = ctx.memory().used();
    let p = densities(basis.n_functions());
    assert!(matches!(
        prepared.response(&ctx, [&p[0], &p[1]], &direction()),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), before);
    drop(prepared);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonfinite_energy_response_is_refused_even_with_finite_potential() {
    use crate::functional::{Density, Value, kernel::LinearizedValue};
    struct InvalidEnergy;
    impl Functional for InvalidEnergy {
        fn name(&self) -> &'static str {
            "invalid-energy"
        }
        fn evaluate(&self, d: &Density) -> Value {
            lda::Slater.evaluate(d)
        }
        fn linearize(&self, d: &Density, direction: &Density) -> Result<LinearizedValue> {
            let mut value = lda::Slater.linearize(d, direction)?;
            value.change.e = f64::NAN;
            Ok(value)
        }
    }
    let ctx = Ctx::new();
    let mol = molecule();
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let prepared =
        Integrator::new(&ctx, Box::new(InvalidEnergy), custom_grid(&mol), &basis).unwrap();
    let before = ctx.memory().used();
    let p = densities(basis.n_functions());
    assert!(matches!(
        prepared.response(&ctx, [&p[0], &p[1]], &direction()),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(ctx.memory().used(), before);
    drop(prepared);
    assert_eq!(ctx.memory().used(), 0);
}
