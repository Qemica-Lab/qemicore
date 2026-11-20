use super::*;

#[test]
fn broken_finite_action_and_continuous_kernel_covariance_are_refused() {
    let mol = water();
    let mut h = springs(&mol, 0.02);
    h.set(3, 3, h.get(3, 3) + 0.01);
    let source = spectrum(&mol, &h);
    let group = group(&source);
    let part = species(&source, &group);
    let ctx = Ctx::new();
    let error = run(&ctx, &source, &part, settings()).unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(error.to_string().contains("Proper(1)"));
    assert_eq!(ctx.memory().used(), 0);

    let mol = molecule(&[(1, [0., 0., -1.]), (1, [0., 0., 1.])]);
    let mut h = Matrix::zeros(6, 6);
    for (axis, k) in [0.01, 0.02, 0.03].into_iter().enumerate() {
        for (i, j, sign) in [(0, 0, 1.), (1, 1, 1.), (0, 1, -1.), (1, 0, -1.)] {
            h.set(3 * i + axis, 3 * j + axis, sign * k);
        }
    }
    let source = spectrum(&mol, &h);
    let group = super::group(&source);
    let part = species(&source, &group);
    let error = run(&ctx, &source, &part, settings()).unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(error.to_string().contains("LinearKernel"), "{error}");
    for values in [[1., 2., 3.], [2., 1., 1.]] {
        let mol = molecule(&[(4, [0., 0., 0.])]);
        let mut h = Matrix::zeros(3, 3);
        for (i, v) in values.into_iter().enumerate() {
            h.set(i, i, v);
        }
        let source = spectrum(&mol, &h);
        let group = super::group(&source);
        let part = species(&source, &group);
        let error = run(&ctx, &source, &part, settings()).unwrap_err();
        assert_eq!(error.code(), "TARGET_UNREACHABLE");
        assert!(error.to_string().contains("AtomicKernel"));
        if values[0] > values[1] {
            assert!(error.to_string().contains("AtomicKernel(1)"));
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn measured_covariance_and_each_orbit_agreement_have_exact_acceptance_boundaries() {
    // Deliberately approximate geometry and generous declared tolerances expose
    // nonzero evidence. These are boundary tests, not accuracy recommendations.
    let mut mol = water();
    mol.atoms[2].position.y += 0.001;
    let source = spectrum(&mol, &springs(&mol, 0.02));
    let group = proper_symmetry::run(
        &Ctx::new(),
        &mol,
        proper_symmetry::Settings {
            rms_tolerance_bohr: 0.001,
            ..group_settings()
        },
    )
    .unwrap();
    assert_eq!(group.operations().len(), 2);
    let part = species(&source, &group);
    let loose = Settings {
        hessian_relative_tolerance: 0.1,
        frequency_tolerance_cm1: 100.,
        inertia_relative_tolerance: 1.,
        energy_tolerance_hartree: 0.1,
        entropy_tolerance_hartree_per_kelvin: 0.1,
        ..settings()
    };
    let result = run(&Ctx::new(), &source, &part, loose).unwrap();
    let maxima = [
        result
            .model_checks()
            .iter()
            .map(|c| c.hessian_relative_residual)
            .fold(0., f64::max),
        result
            .agreement()
            .iter()
            .map(|c| c.frequency_difference_cm1)
            .fold(0., f64::max),
        result
            .agreement()
            .iter()
            .map(|c| c.inertia_relative_difference)
            .fold(0., f64::max),
        result
            .agreement()
            .iter()
            .map(|c| c.energy_difference_hartree)
            .fold(0., f64::max),
        result
            .agreement()
            .iter()
            .map(|c| c.entropy_difference_hartree_per_kelvin)
            .fold(0., f64::max),
    ];
    for (field, maximum) in maxima.into_iter().enumerate() {
        assert!(maximum > 0., "field {field} has no exercised difference");
        for accepted in [true, false] {
            let value = if accepted {
                maximum
            } else {
                maximum.next_down()
            };
            let mut controls = loose;
            match field {
                0 => controls.hessian_relative_tolerance = value,
                1 => controls.frequency_tolerance_cm1 = value,
                2 => controls.inertia_relative_tolerance = value,
                3 => controls.energy_tolerance_hartree = value,
                _ => controls.entropy_tolerance_hartree_per_kelvin = value,
            }
            let ctx = Ctx::new();
            let observed = run(&ctx, &source, &part, controls);
            if accepted {
                assert!(observed.is_ok(), "{field}: {observed:?}");
            } else {
                assert_eq!(observed.unwrap_err().code(), "TARGET_UNREACHABLE");
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn signed_mode_and_rigid_shape_inconsistency_is_not_hidden_by_loose_tolerances() {
    let mut source = hydrogen(0.02);
    source.components[1].vibrations.wavenumbers[0] *= -1.;
    let group = group(&source);
    let part = species(&source, &group);
    let error = run(
        &Ctx::new(),
        &source,
        &part,
        Settings {
            frequency_tolerance_cm1: 1e10,
            ..settings()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    assert!(error.to_string().contains("signed branches"));
    let mut source = hydrogen(0.02);
    source.components[1].vibrations.rigid.pop();
    let group = super::group(&source);
    let part = species(&source, &group);
    assert_eq!(
        run(&Ctx::new(), &source, &part, settings())
            .unwrap_err()
            .code(),
        "TARGET_UNREACHABLE"
    );
}

#[test]
fn frame_site_covariance_and_worker_counts_preserve_the_complete_thermal_composition() {
    let mol = water();
    let h = springs(&mol, 0.02);
    let source = spectrum(&mol, &h);
    let group = group(&source);
    let part = species(&source, &group);
    let original = run(&Ctx::new(), &source, &part, settings()).unwrap();
    let order = [2, 0, 1];
    let r = [[0.6, -0.8, 0.], [0.8, 0.6, 0.], [0., 0., 1.]];
    let sites: Vec<_> = order
        .iter()
        .map(|&i| {
            let a = &mol.atoms[i];
            let p = [a.position.x, a.position.y, a.position.z];
            let moved = std::array::from_fn(|k| {
                (0..3).map(|j| r[k][j] * p[j]).sum::<f64>() + [3., -5., 2.][k]
            });
            (a.z, moved)
        })
        .collect();
    let moved_mol = molecule(&sites);
    let mut moved_h = Matrix::zeros(9, 9);
    for i in 0..3 {
        for j in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    let mut value = 0.;
                    for c in 0..3 {
                        for d in 0..3 {
                            value += r[a][c] * h.get(3 * order[i] + c, 3 * order[j] + d) * r[b][d];
                        }
                    }
                    moved_h.set(3 * i + a, 3 * j + b, value);
                }
            }
        }
    }
    let moved_source = spectrum(&moved_mol, &moved_h);
    let moved_group = super::group(&moved_source);
    let moved_part = species(&moved_source, &moved_group);
    let moved = run(&Ctx::new(), &moved_source, &moved_part, settings()).unwrap();
    let a = original.corrections();
    let b = moved.corrections();
    close(a.zero_point_energy, b.zero_point_energy, 1e-10);
    close(a.thermal_energy, b.thermal_energy, 1e-10);
    close(a.enthalpy, b.enthalpy, 1e-10);
    close(a.gibbs, b.gibbs, 1e-10);
    close(a.entropy.total(), b.entropy.total(), 1e-10);
    assert_eq!(a.entropy.mixing.to_bits(), b.entropy.mixing.to_bits());
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &source, &part, settings()).unwrap()))
                .collect();
            for handle in handles {
                let actual = handle.join().unwrap();
                assert_eq!(actual.corrections(), original.corrections());
                assert_eq!(actual.model_checks(), original.model_checks());
                assert_eq!(actual.agreement(), original.agreement());
                for (a, b) in actual.components().iter().zip(original.components()) {
                    assert_eq!(bits(a), bits(b));
                }
            }
        });
    }
}
