use super::*;

#[test]
fn paired_worker_bits_seed_linearity_and_rigid_translation() {
    let base = Ctx::new();
    let m = molecule(-1, 2);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let r = Reference::new(
                    &ctx,
                    &m,
                    pair.basis(),
                    &sites,
                    settings(),
                    Spin::Unrestricted,
                    functional(2),
                    grid(),
                )
                .unwrap();
                let out = r.directional(&D).unwrap();
                let negative = r.directional(&D.map(|d| d.map(|v| -0.5 * v))).unwrap();
                let scaled = |m: &Matrix<f64>| m.axpy(-1.5, m).unwrap();
                near(
                    &negative.weighted_density,
                    &scaled(&out.weighted_density),
                    2e-9,
                );
                for s in 0..2 {
                    near(
                        &negative.relaxed.spin[s].density,
                        &scaled(&out.relaxed.spin[s].density),
                        2e-9,
                    );
                    near(
                        &negative.relaxed.spin[s].fock,
                        &scaled(&out.relaxed.spin[s].fock),
                        2e-9,
                    );
                }
                for direction in [[[0.; 3]; 2], [[0.2, -0.3, 0.1]; 2]] {
                    let translation = r.directional(&direction).unwrap();
                    assert!(translation.energy_derivative.abs() < 2e-10);
                    assert!(translation.weighted_density.max_abs() < 2e-9);
                    for s in &translation.relaxed.spin {
                        assert!(s.density.max_abs() < 2e-9);
                        assert!(s.fock.max_abs() < 2e-9);
                    }
                }
                let bits: Vec<_> = out
                    .relaxed
                    .spin
                    .iter()
                    .flat_map(|s| [&s.density, &s.coefficients, &s.fock, &s.mo_fock])
                    .chain([&out.weighted_density])
                    .flat_map(Matrix::as_slice)
                    .map(|v| v.to_bits())
                    .chain([
                        out.energy_derivative.to_bits(),
                        out.energy_consistency_change.to_bits(),
                    ])
                    .collect();
                if let Some(expected) = &baseline {
                    assert_eq!(expected, &bits);
                } else {
                    baseline = Some(bits);
                }
                drop(negative);
                drop(out);
                drop(r);
                assert_eq!(ctx.memory().used(), 0);
            });
    }
}

#[test]
fn pure_exact_exchange_matches_native_valence_uhf_response() {
    let ctx = Ctx::new();
    let m = molecule(-1, 2);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let controls = settings();
    let r = Reference::new(
        &ctx,
        &m,
        pair.basis(),
        &sites,
        controls,
        Spin::Unrestricted,
        Box::new(Mixture::new("HF limit", 1., &[]).unwrap()),
        grid(),
    )
    .unwrap();
    let hf = qemicore_scf::model::response::Reference::new(
        &ctx,
        &m,
        pair.basis(),
        &sites,
        qemicore_scf::model::response::Settings {
            envelope: controls.energy.model.envelope,
            radial: qemicore_ints::relativistic::semilocal::analytic::DirectionalSettings {
                value: qemicore_ints::relativistic::semilocal::analytic::Settings {
                    tolerance: controls.energy.model.scf.radial.tolerance,
                    max_rounds: controls.energy.model.scf.radial.max_rounds,
                },
                derivative_tolerance: controls.derivative_tolerance,
            },
        },
    )
    .unwrap();
    let a = r.directional(&D).unwrap();
    let b = hf.directional(&D).unwrap();
    assert!((r.state().energy_total() - hf.state().energy_total()).abs() < 2e-9);
    assert!((a.energy_derivative - b.energy_derivative).abs() < 2e-9);
    near(&a.weighted_density, &b.weighted_density, 2e-8);
    for s in 0..2 {
        near(&a.relaxed.spin[s].density, &b.relaxed.spin[s].density, 2e-8);
        near(&a.relaxed.spin[s].fock, &b.relaxed.spin[s].fock, 2e-8);
    }
}

#[test]
fn second_order_exact_exchange_hessian_matches_native_uhf_and_worker_bits() {
    let base = Ctx::new();
    let m = molecule(-1, 2);
    let pair = ecp_library::build(&base, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let controls = settings();
    let hf = qemicore_scf::model::response::Reference::new(
        &base,
        &m,
        pair.basis(),
        &sites,
        qemicore_scf::model::response::Settings {
            envelope: controls.energy.model.envelope,
            radial: qemicore_ints::relativistic::semilocal::analytic::DirectionalSettings {
                value: qemicore_ints::relativistic::semilocal::analytic::Settings {
                    tolerance: controls.energy.model.scf.radial.tolerance,
                    max_rounds: controls.energy.model.scf.radial.max_rounds,
                },
                derivative_tolerance: controls.derivative_tolerance,
            },
        },
    )
    .unwrap();
    let expected = hf
        .hessian(response::hessian::HessianSettings::default())
        .unwrap();
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let r = Reference::new_second_order(
                    &ctx,
                    &m,
                    pair.basis(),
                    &sites,
                    controls,
                    Spin::Unrestricted,
                    Box::new(Mixture::new("HF limit", 1., &[]).unwrap()),
                    grid(),
                )
                .unwrap();
                let h = r
                    .hessian(response::hessian::HessianSettings::default())
                    .unwrap();
                near(&h.matrix, &expected.matrix, 2e-8);
                let bits: Vec<_> = h
                    .matrix
                    .as_slice()
                    .iter()
                    .chain(h.gradient.iter().flatten())
                    .chain(h.residuals.iter())
                    .map(|v| v.to_bits())
                    .collect();
                if let Some(b) = &baseline {
                    assert_eq!(b, &bits);
                } else {
                    baseline = Some(bits);
                }
                drop(h);
                drop(r);
                assert_eq!(ctx.memory().used(), 0);
            });
    }
}
