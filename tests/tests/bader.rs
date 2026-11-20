//! Native finite-box basin integration; no external reference engine.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_props::bader::{self, Grid, Partition};
use qemicore_tensor::dual::Dual;

fn grid(counts: [usize; 3], spacing: [f64; 3]) -> Grid {
    Grid::new([Length::bohr(0.0); 3], spacing.map(Length::bohr), counts).unwrap()
}
fn integrate(p: &Partition<'_, '_>, ctx: &Ctx, field: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; p.basins().len()];
    p.integrate_into(ctx, field, &mut out).unwrap();
    out
}
fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "{a:.17e} != {b:.17e}, tolerance {tol}"
    );
}

#[test]
fn unequal_uphill_flux_splits_a_plateau_fractionally() {
    let ctx = Ctx::new();
    let g = grid([3, 2, 2], [1.0; 3]);
    let rho = [3., 3., 3., 3., 1., 1., 1., 1., 2., 2., 2., 2.];
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    assert_eq!(p.basins().len(), 2);
    assert_eq!(p.plateau_points(), 12);
    assert_eq!(p.basins()[0].representative, 0);
    assert_eq!(p.basins()[1].representative, 8);
    assert!(
        p.basins()
            .iter()
            .all(|b| b.maximum_points == 4 && b.boundary_maximum)
    );
    let population = integrate(&p, &ctx, &rho);
    close(population[0], 44. / 3., 4e-15);
    close(population[1], 28. / 3., 4e-15);
    let mut probe = [0.; 12];
    probe[5] = 1.;
    let weights = integrate(&p, &ctx, &probe);
    close(weights[0], 2. / 3., 2e-16);
    close(weights[1], 1. / 3., 2e-16);
    let volumes = integrate(&p, &ctx, &[1.; 12]);
    close(volumes.iter().sum(), 12., 4e-15);
}

#[test]
fn reverse_integrals_match_independent_dense_forward_weights() {
    // Independent explicit point-by-basin recurrence, descending density.
    // Unequal samples make this the paper's recurrence without plateau choices.
    let ctx = Ctx::new();
    let h: [f64; 3] = [0.5, 1., 2.];
    let g = grid([3; 3], h);
    let rho: Vec<_> = (0..27).map(|i| f64::from((17 * i) % 27 + 1)).collect();
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    assert_eq!(p.plateau_points(), 0);
    let nbasin = p.basins().len();
    assert!(nbasin > 1);
    let mut weights = vec![vec![0.; nbasin]; 27];
    let mut order: Vec<_> = (0..27).collect();
    order.sort_by(|&a, &b| rho[b].partial_cmp(&rho[a]).unwrap());
    for i in order {
        let c = [i / 9, i / 3 % 3, i % 3];
        let mut edges = Vec::new();
        for a in 0..3 {
            for sign in [-1isize, 1] {
                let mut next = c;
                let coord = isize::try_from(c[a]).unwrap() + sign;
                if !(0..3).contains(&coord) {
                    continue;
                }
                next[a] = usize::try_from(coord).unwrap();
                let j = 9 * next[0] + 3 * next[1] + next[2];
                if rho[j] > rho[i] {
                    edges.push((j, (rho[j] - rho[i]) / h[a].powi(2)));
                }
            }
        }
        if edges.is_empty() {
            let b = p
                .basins()
                .iter()
                .position(|b| b.representative == i)
                .unwrap();
            weights[i][b] = 1.;
        } else {
            let total: f64 = edges.iter().map(|(_, f)| f).sum();
            for (j, f) in edges {
                let neighbor = weights[j].clone();
                for (weight, next) in weights[i].iter_mut().zip(neighbor) {
                    *weight += f / total * next;
                }
            }
        }
    }
    let mut split = false;
    for i in 0..27 {
        let mut probe = [0.; 27];
        probe[i] = 1.;
        let actual = integrate(&p, &ctx, &probe);
        for b in 0..nbasin {
            close(actual[b], weights[i][b], 5e-16);
        }
        close(actual.iter().sum(), 1., 5e-16);
        split |= actual.iter().filter(|&&x| x > 0.).count() > 1;
    }
    assert!(split, "must exercise a fractional boundary");
    let field: Vec<_> = (0..27).map(|i| (f64::from(i) - 13.) / 7.).collect();
    let actual = integrate(&p, &ctx, &field);
    for b in 0..nbasin {
        let expected: f64 = (0..27).map(|i| field[i] * weights[i][b]).sum();
        close(actual[b], expected, 3e-15);
    }
}

#[test]
fn symmetric_gaussians_conserve_population_and_refine_against_analytic_integrals() {
    let ctx = Ctx::new();
    // Two separable smooth peaks at x=+-2, with the exact dividing plane x=0.
    // Full midpoint cells cover [-5,5]^3 for both grids. The exact finite-box
    // integral differs from the full-space value below 1e-12 (erfc(6)).
    let expected = (std::f64::consts::PI / 4.).powf(1.5);
    let mut errors = Vec::new();
    for n in [21, 41] {
        let h = 10. / n as f64;
        let g = Grid::new(
            [Length::bohr(-5. + h / 2.); 3],
            [Length::bohr(h); 3],
            [n; 3],
        )
        .unwrap();
        let rho: Vec<_> = (0..g.len())
            .map(|i| {
                let [x, y, z] = g.point(i).unwrap().map(Length::as_bohr);
                (-4. * ((x - 2.).powi(2) + y * y + z * z)).exp()
                    + (-4. * ((x + 2.).powi(2) + y * y + z * z)).exp()
            })
            .collect();
        let p = Partition::new(&ctx, &g, &rho).unwrap();
        assert_eq!(p.basins().len(), 2);
        assert!(p.basins().iter().all(|b| !b.boundary_maximum));
        let out = integrate(&p, &ctx, &rho);
        close(out[0], out[1], 2e-14);
        // Compensated independent quadrature: a naive 68,921-term sum loses
        // small positive tails and is less accurate than the tested integral.
        let (mut raw, mut correction) = (0.0, 0.0);
        for &value in &rho {
            let term = value * g.cell_volume() - correction;
            let next = raw + term;
            correction = (next - raw) - term;
            raw = next;
        }
        close(out.iter().sum(), raw, 2e-14);
        errors.push((out[0] - expected).abs());
    }
    assert!(errors[0] < 1e-4, "{errors:?}");
    assert!(
        errors[1] < 1e-12 && errors[1] < errors[0] * 1e-3,
        "{errors:?}"
    );
}

#[test]
fn constant_and_zero_tail_plateaus_are_explicit_and_never_atom_labels() {
    let ctx = Ctx::new();
    let g = grid([3; 3], [1.; 3]);
    let constant = [2.; 27];
    let p = Partition::new(&ctx, &g, &constant).unwrap();
    assert_eq!(p.basins().len(), 1);
    assert_eq!(p.basins()[0].maximum_points, 27);
    assert!(p.basins()[0].boundary_maximum);
    assert_eq!(integrate(&p, &ctx, &constant), [54.]);
    let mut rho = [0.; 27];
    rho[13] = 2.;
    let p = bader::partition_grid(&ctx, &g, &rho).unwrap();
    assert_eq!(p.plateau_points(), 26);
    assert_eq!(p.basins()[0].representative, 13);
    assert!(!p.basins()[0].boundary_maximum);
    assert_eq!(integrate(&p, &ctx, &rho), [2.]);
    close(integrate(&p, &ctx, &[1.; 27])[0], 27., 1e-14);
}

#[test]
fn native_gaussian_density_and_signed_spin_use_the_same_partition() {
    use qemicore_basis::BasisSet;
    use qemicore_dft::basis_eval::Gaussian;
    use qemicore_mol::io::xyz;
    use qemicore_props::field;
    use qemicore_tensor::dense::Matrix;

    let ctx = Ctx::new();
    let mol = xyz::parse("1\nhydrogen\nH 0 0 0\n", 0, 2).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let gaussian = Gaussian::new(&ctx, &basis).unwrap();
    let density = Matrix::from_col_major(1, 1, vec![1.]).unwrap();
    let g = Grid::new([Length::bohr(-6.); 3], [Length::bohr(0.3); 3], [41; 3]).unwrap();
    let positions: Vec<_> = (0..g.len()).map(|i| g.point(i).unwrap()).collect();
    let mut rho = vec![0.; g.len()];
    field::density_into(&ctx, &gaussian, &density, &positions, &mut rho).unwrap();
    let p = bader::partition_grid(&ctx, &g, &rho).unwrap();
    assert_eq!(p.basins().len(), 1);
    assert_eq!(p.basins()[0].representative, (20 * 41 + 20) * 41 + 20);
    assert_eq!(p.basins()[0].maximum_points, 1);
    let out = integrate(&p, &ctx, &rho);
    // Finite-box sampled quadrature, not a renormalized atom population.
    close(out[0], 1., 5e-5);
    let spin: Vec<_> = rho.iter().map(|r| -0.5 * r).collect();
    let child = ctx.child("bader/spin");
    close(integrate(&p, &child, &spin)[0], -0.5 * out[0], 1e-15);
}

#[test]
fn dual_channels_are_field_derivatives_at_fixed_partition() {
    let ctx = Ctx::new();
    let g = grid([3, 2, 2], [0.5, 1., 2.]);
    let rho = [3., 3., 3., 3., 1., 1., 1., 1., 2., 2., 2., 2.];
    let p = Partition::new(&ctx, &g, &rho).unwrap();
    let field: Vec<_> = (0..12)
        .map(|i| Dual {
            value: f64::from(i),
            derivative: 2. * f64::from(i) - 3.,
        })
        .collect();
    let mut output = vec![Dual::constant(0.); 2];
    p.integrate_into(&ctx, &field, &mut output).unwrap();
    let values = integrate(&p, &ctx, &field.iter().map(|x| x.value).collect::<Vec<_>>());
    let derivatives = integrate(
        &p,
        &ctx,
        &field.iter().map(|x| x.derivative).collect::<Vec<_>>(),
    );
    for b in 0..2 {
        assert_eq!(output[b].value.to_bits(), values[b].to_bits());
        close(output[b].derivative, derivatives[b], 2e-14);
    }
    let eps = 1e-4;
    let plus = integrate(
        &p,
        &ctx,
        &field
            .iter()
            .map(|x| x.value + eps * x.derivative)
            .collect::<Vec<_>>(),
    );
    let minus = integrate(
        &p,
        &ctx,
        &field
            .iter()
            .map(|x| x.value - eps * x.derivative)
            .collect::<Vec<_>>(),
    );
    for b in 0..2 {
        close(
            (plus[b] - minus[b]) / (2. * eps),
            output[b].derivative,
            1e-10,
        );
    }
    let mut bad = field;
    bad[0].derivative = f64::NAN;
    assert!(p.integrate_into(&ctx, &bad, &mut output).is_err());
}

#[test]
fn density_scaling_and_thread_count_do_not_change_basin_identity() {
    let mut reference = None;
    for threads in [1, 2, 8] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let g = grid([9, 8, 7], [0.5, 1., 2.]);
                let rho: Vec<_> = (0..g.len()).map(|i| ((i * 17) % 503 + 1) as f64).collect();
                let p = Partition::new(&ctx, &g, &rho).unwrap();
                let field: Vec<_> = (0..g.len()).map(|i| (i as f64).sin()).collect();
                let values = integrate(&p, &ctx, &field);
                for scale in [2f64.powi(-500), 2f64.powi(500)] {
                    let scaled: Vec<_> = rho.iter().map(|r| r * scale).collect();
                    let other = Partition::new(&ctx, &g, &scaled).unwrap();
                    assert_eq!(
                        other
                            .basins()
                            .iter()
                            .map(|b| b.representative)
                            .collect::<Vec<_>>(),
                        p.basins()
                            .iter()
                            .map(|b| b.representative)
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(integrate(&other, &ctx, &field), values);
                }
                (
                    p.basins().to_vec(),
                    values.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                )
            });
        if let Some(expected) = &reference {
            assert_eq!(&result, expected);
        }
        reference = Some(result);
    }
}

#[test]
fn shape_units_and_invalid_density_are_validated_before_admission() {
    let origin = [Length::bohr(0.); 3];
    for counts in [[0, 2, 2], [1, 2, 2], [usize::MAX; 3], [129; 3]] {
        assert!(Grid::new(origin, [Length::bohr(1.); 3], counts).is_err());
    }
    for h in [0., -1., f64::NAN, f64::INFINITY, 1e-200, 1e200] {
        assert!(Grid::new(origin, [Length::bohr(h); 3], [2; 3]).is_err());
    }
    assert!(Grid::new([Length::bohr(1e100); 3], [Length::bohr(1.); 3], [2; 3]).is_err());
    let g = grid([2; 3], [1.; 3]);
    assert_eq!(
        g.point(7).unwrap().map(|x| x.as_bohr().to_bits()),
        [1.0f64.to_bits(); 3]
    );
    assert!(g.point(8).is_none());
    assert!(!g.is_empty());
    let angstrom = Grid::new(origin, [Length::angstrom(1.); 3], [2; 3]).unwrap();
    close(
        angstrom.cell_volume(),
        qemicore_common::units::BOHR_PER_ANGSTROM.powi(3),
        2e-15,
    );
    let ctx = Ctx::new().with_memory_limit(0);
    for invalid in [
        vec![0.; 8],
        vec![1.; 7],
        vec![-1.; 8],
        vec![f64::NAN; 8],
        vec![f64::INFINITY; 8],
    ] {
        assert_eq!(
            Partition::new(&ctx, &g, &invalid).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert!(bader::partition_bytes(0).is_err());
    assert!(bader::integration_bytes::<f64>(usize::MAX).is_err());
}

#[test]
fn retained_peak_exact_scratch_and_failure_cleanup() {
    let g = grid([41; 3], [1.; 3]);
    let rho = vec![1.; g.len()];
    let retained = bader::partition_bytes(g.len()).unwrap();
    let scratch = bader::integration_bytes::<Dual>(g.len()).unwrap();
    assert!(retained > 1 << 20);
    assert!(scratch > 1 << 20);
    let short = Ctx::new().with_memory_limit(retained - 1);
    assert_eq!(
        Partition::new(&short, &g, &rho).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(retained + scratch);
    {
        let p = Partition::new(&ctx, &g, &rho).unwrap();
        assert_eq!(ctx.memory().used(), retained);
        let field = vec![Dual::constant(1.); g.len()];
        let mut out = [Dual::constant(0.)];
        p.integrate_into(&ctx, &field, &mut out).unwrap();
        assert_eq!(out[0].value.to_bits(), (g.len() as f64).to_bits());
        assert_eq!(ctx.memory().used(), retained);
        let other = Ctx::new();
        assert!(p.integrate_into(&other, &field, &mut out).is_err());
        assert_eq!(other.memory().used(), 0);
    }
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(retained + scratch - 1);
    {
        let p = Partition::new(&short, &g, &rho).unwrap();
        assert_eq!(
            p.integrate_into(
                &short,
                &vec![Dual::constant(1.); g.len()],
                &mut [Dual::constant(0.)]
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), retained);
    }
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn overflow_underflow_cancellation_and_buffer_mismatches_refuse() {
    let g = grid([2; 3], [1.; 3]);
    let rho = [1.; 8];
    let ctx = Ctx::new();
    {
        let p = Partition::new(&ctx, &g, &rho).unwrap();
        let retained = ctx.memory().used();
        assert!(p.integrate_into(&ctx, &[1.; 7], &mut [0.]).is_err());
        assert!(p.integrate_into(&ctx, &rho, &mut []).is_err());
        assert!(
            p.integrate_into(&ctx, &[f64::INFINITY; 8], &mut [0.])
                .is_err()
        );
        assert_eq!(
            p.integrate_into(&ctx, &[f64::MAX; 8], &mut [0.])
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), retained);
        ctx.cancel_token().cancel();
        assert!(p.integrate_into(&ctx, &rho, &mut [0.]).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(Partition::new(&ctx, &g, &rho).is_err());
    let ctx = Ctx::new();
    let tiny = f64::from_bits(1);
    // One zero plateau borders a subnormal and an enormous peak. A positive
    // flux would round to zero, so no silently disconnected graph is returned.
    let rho = [tiny, 0., 0., 0., 0., 0., 0., f64::MAX];
    assert_eq!(
        Partition::new(&ctx, &g, &rho).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}
