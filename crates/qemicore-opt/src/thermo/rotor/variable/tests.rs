use super::super::{BOLTZMANN_HARTREE_PER_KELVIN, MAX_CUTOFF, MAX_HARMONICS};
use super::*;

fn settings() -> Settings {
    Settings {
        cutoff: 12,
        symmetry: 1,
        points: 129,
        energy_tolerance: Energy::hartree(1e-10),
        overlap_tolerance: 1e-10,
    }
}

fn potential(coefficients: &[[Energy; 2]]) -> Fourier<'_> {
    Fourier {
        offset: Energy::hartree(0.),
        coefficients,
    }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} versus {b}, tolerance {tolerance}"
    );
}

fn constant() -> Inertia<'static> {
    Inertia {
        mean: 1000.,
        coefficients: &[],
    }
}

#[test]
fn constant_inertia_reduces_to_existing_spectra_and_thermal_statistics() {
    let ctx = Ctx::new();
    let coefficients = [[0.001, 0.002], [-0.0003, 0.0005]].map(|p| p.map(Energy::hartree));
    for coefficients in [&[][..], &coefficients[..]] {
        let p = potential(coefficients);
        let a = run(&ctx, constant(), p, settings())
            .unwrap()
            .into_accepted()
            .unwrap();
        let b = super::super::run(&ctx, 1000., p, settings().cutoff, 1).unwrap();
        for (&x, &y) in a.spectrum.levels.iter().zip(&b.levels) {
            close(x, y, 1e-12);
        }
        for temperature in [20., 300., 1000.] {
            let x = a.spectrum.thermal(&ctx, temperature).unwrap();
            let y = b.thermal(&ctx, temperature).unwrap();
            close(x.log_partition, y.log_partition, 1e-9);
            close(x.energy, y.energy, 1e-12);
            close(x.entropy, y.entropy, 1e-12);
            close(x.heat_capacity, y.heat_capacity, 1e-12);
        }
        assert!(
            a.algebra
                .iter()
                .all(|d| d.normalization_error < 1e-11 && d.generalized_residual < 1e-11)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn varying_metric_free_levels_match_independent_arc_length_not_mean_inertia() {
    // I(theta)=1000*(1+0.3*cos(theta))². The exact arc coordinate is
    // s=sqrt(1000)*(theta+0.3*sin(theta)); circumference is 2*pi*sqrt(1000).
    let inertia = Inertia {
        mean: 1045.,
        coefficients: &[[600., 0.], [45., 0.]],
    };
    let result = run(
        &Ctx::new(),
        inertia,
        potential(&[]),
        Settings {
            cutoff: 20,
            ..settings()
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    for (i, &level) in result.spectrum.levels.iter().take(11).enumerate() {
        close(level, (i.div_ceil(2) as f64).powi(2) / 2000., 1e-11);
    }
    assert!((result.spectrum.levels[1] - 0.5 / inertia.mean).abs() > 1e-5);
    assert!(result.algebra.iter().all(|d| d.overlap_condition > 1.2));
    // Quadrature agreement at an inadequate cutoff is not basis convergence.
    let small = run(
        &Ctx::new(),
        inertia,
        potential(&[]),
        Settings {
            cutoff: 2,
            ..settings()
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert!((small.spectrum.levels[4] - 4. / 2000.).abs() > 1e-6);
}

fn basis(index: usize, theta: f64) -> (f64, f64) {
    if index == 0 {
        return (1., 0.);
    }
    let m = index.div_ceil(2) as f64;
    let (s, c) = (m * theta).sin_cos();
    let root = 2_f64.sqrt();
    if index % 2 == 1 {
        (root * c, -root * m * s)
    } else {
        (root * s, root * m * c)
    }
}

#[test]
fn weak_matrices_match_direct_weighted_basis_quadrature_with_sine_terms() {
    let ctx = Ctx::new();
    let inertia = Inertia {
        mean: 1500.,
        coefficients: &[[200., -300.], [100., 75.]],
    };
    let coeffs = [[0.002, -0.003], [0.001, 0.0007]].map(|p| p.map(Energy::hartree));
    let (s, h) = algebra::assemble(&ctx, inertia, potential(&coeffs), 4, 257).unwrap();
    for i in 0..9 {
        for j in 0..9 {
            let mut overlap = 0.;
            let mut energy = 0.;
            for q in 0..2048 {
                let theta = std::f64::consts::TAU * (f64::from(q) + 0.5) / 2048.;
                let metric = 1500. + 200. * theta.cos() - 300. * theta.sin()
                    + 100. * (2. * theta).cos()
                    + 75. * (2. * theta).sin();
                let weight = (metric / 1500.).sqrt();
                let v = 0.002 * theta.cos() - 0.003 * theta.sin()
                    + 0.001 * (2. * theta).cos()
                    + 0.0007 * (2. * theta).sin();
                let (a, da) = basis(i, theta);
                let (b, db) = basis(j, theta);
                overlap += weight * a * b / 2048.;
                energy += (da * db / (3000. * weight) + v * weight * a * b) / 2048.;
            }
            close(s.get(i, j), overlap, 1e-13);
            close(h.get(i, j), energy, 1e-14);
        }
    }
    assert!((s.get(0, 1)).abs() > 0.01); // Flat-measure identity would fail.
}

#[test]
fn unresolved_quadrature_retains_mismatch_and_dense_grid_reproduces_final_solve() {
    let mut coeffs = [[0.; 2]; 6];
    coeffs[5][0] = 990.;
    let inertia = Inertia {
        mean: 1000.,
        coefficients: &coeffs,
    };
    let settings = Settings {
        cutoff: 8,
        points: 81,
        ..settings()
    };
    let p = potential(&[]);
    let result = run(&Ctx::new(), inertia, p, settings).unwrap();
    assert_eq!(result.grids, [81, 163, 327]);
    assert_eq!(result.status, Status::QuadratureMismatch);
    assert!(result.changes.iter().any(|c| !c.passes(settings)));
    assert_eq!(
        result.into_accepted().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
    let settings = Settings {
        points: 2049,
        ..settings
    };
    let result = run(&Ctx::new(), inertia, p, settings)
        .unwrap()
        .into_accepted()
        .unwrap();
    let direct = algebra::compute(&Ctx::new(), inertia, p, settings, result.grids[2]).unwrap();
    assert_eq!(
        format!("{:?}", result.spectrum),
        format!("{:?}", direct.spectrum)
    );
}

fn rotate(values: &[[f64; 2]], angle: f64) -> Vec<[f64; 2]> {
    values
        .iter()
        .enumerate()
        .map(|(n, [a, b])| {
            let (s, c) = ((n + 1) as f64 * angle).sin_cos();
            [a * c + b * s, -a * s + b * c]
        })
        .collect()
}

#[test]
fn angular_origin_offsets_and_joint_energy_inertia_scaling_preserve_physics() {
    let ctx = Ctx::new();
    let inertia = Inertia {
        mean: 1000.,
        coefficients: &[[200., -100.]],
    };
    let raw = [[0.002, 0.001]];
    let coeffs = raw.map(|p| p.map(Energy::hartree));
    let result = run(&ctx, inertia, potential(&coeffs), settings())
        .unwrap()
        .into_accepted()
        .unwrap();
    let shifted_i = rotate(inertia.coefficients, 0.37);
    let shifted_v: Vec<_> = rotate(&raw, 0.37)
        .iter()
        .map(|p| p.map(Energy::hartree))
        .collect();
    let shifted = run(
        &ctx,
        Inertia {
            coefficients: &shifted_i,
            ..inertia
        },
        potential(&shifted_v),
        settings(),
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    for (a, b) in result.spectrum.levels.iter().zip(&shifted.spectrum.levels) {
        close(*a, *b, 1e-12);
    }
    for offset in [-1e100, 2., 1e100] {
        let p = Fourier {
            offset: Energy::hartree(offset),
            coefficients: &coeffs,
        };
        let changed = run(&ctx, inertia, p, settings())
            .unwrap()
            .into_accepted()
            .unwrap();
        assert_eq!(result.spectrum.levels, changed.spectrum.levels);
        let a = result.spectrum.thermal(&ctx, 300.).unwrap();
        let b = changed.spectrum.thermal(&ctx, 300.).unwrap();
        assert_eq!(a.entropy.to_bits(), b.entropy.to_bits());
        assert_eq!(a.heat_capacity.to_bits(), b.heat_capacity.to_bits());
        close(b.ground_energy, offset + a.ground_energy, 0.);
    }
    let doubled = [[400., -200.]];
    let half = raw.map(|p| p.map(|v| Energy::hartree(0.5 * v)));
    let scaled = run(
        &ctx,
        Inertia {
            mean: 2000.,
            coefficients: &doubled,
        },
        potential(&half),
        settings(),
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    for (a, b) in result.spectrum.levels.iter().zip(&scaled.spectrum.levels) {
        close(0.5 * a, *b, 1e-13);
    }
}

#[test]
fn symmetry_divides_both_models_and_only_changes_conventional_state_counting() {
    let ctx = Ctx::new();
    let inertia = Inertia {
        mean: 1000.,
        coefficients: &[[0., 0.], [100., 50.]],
    };
    let coeffs = [[0., 0.], [0.001, -0.002]].map(|p| p.map(Energy::hartree));
    let a = run(&ctx, inertia, potential(&coeffs), settings())
        .unwrap()
        .into_accepted()
        .unwrap();
    let b = run(
        &ctx,
        inertia,
        potential(&coeffs),
        Settings {
            symmetry: 2,
            ..settings()
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(a.spectrum.levels, b.spectrum.levels);
    let a = a.spectrum.thermal(&ctx, 300.).unwrap();
    let b = b.spectrum.thermal(&ctx, 300.).unwrap();
    close(
        a.entropy - b.entropy,
        BOLTZMANN_HARTREE_PER_KELVIN * 2_f64.ln(),
        1e-15,
    );
    close(a.energy, b.energy, 0.);
    assert!(
        run(
            &ctx,
            inertia,
            potential(&coeffs),
            Settings {
                symmetry: 3,
                ..settings()
            }
        )
        .is_err()
    );
    assert!(
        run(
            &ctx,
            Inertia {
                mean: 1000.,
                coefficients: &[[1., 0.]]
            },
            potential(&coeffs),
            Settings {
                symmetry: 2,
                ..settings()
            }
        )
        .is_err()
    );
}

#[test]
fn malformed_models_and_controls_are_refused_without_partial_allocation() {
    let ctx = Ctx::new();
    for mean in [0., -1., f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(
            run(
                &ctx,
                Inertia {
                    mean,
                    coefficients: &[]
                },
                potential(&[]),
                settings()
            )
            .is_err()
        );
    }
    for coeff in [f64::NAN, f64::INFINITY, 1000., 999.999_999_9] {
        assert!(
            run(
                &ctx,
                Inertia {
                    mean: 1000.,
                    coefficients: &[[coeff, 0.]]
                },
                potential(&[]),
                settings()
            )
            .is_err()
        );
    }
    assert!(
        run(
            &ctx,
            Inertia {
                mean: 1.,
                coefficients: &[[0.; 2]; 65]
            },
            potential(&[]),
            settings()
        )
        .is_err()
    );
    for points in [0, 2, 65, 128, 4097, usize::MAX] {
        assert!(
            workspace_bytes(Settings {
                points,
                ..settings()
            })
            .is_err()
        );
    }
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            workspace_bytes(Settings {
                overlap_tolerance: bad,
                ..settings()
            })
            .is_err()
        );
        assert!(
            workspace_bytes(Settings {
                energy_tolerance: Energy::hartree(bad),
                ..settings()
            })
            .is_err()
        );
    }
    for cutoff in [0, 129] {
        assert!(
            workspace_bytes(Settings {
                cutoff,
                ..settings()
            })
            .is_err()
        );
    }
    assert!(
        workspace_bytes(Settings {
            symmetry: 0,
            ..settings()
        })
        .is_err()
    );
    assert!(
        workspace_bytes(Settings {
            overlap_tolerance: 1.1,
            ..settings()
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_memory_and_last_progress_cancellation_release_owners() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        parent: Ctx,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.iteration == Some(2) {
                self.parent.cancel_token().cancel();
            }
        }
    }
    let bytes = workspace_bytes(settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    run(&ctx, constant(), potential(&[]), settings()).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, constant(), potential(&[]), settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        run(
            &Ctx::new().with_memory_limit(bytes - 1),
            constant(),
            potential(&[]),
            settings()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let live = ctx.clone().with_progress(Arc::new(Cancel {
        parent: ctx.clone(),
    }));
    assert_eq!(
        run(&live, constant(), potential(&[]), settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        run(&ctx, constant(), potential(&[]), settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn maximum_cutoff_harmonics_and_quadrature_fit_the_declared_peak() {
    let mut coeffs = [[0.; 2]; MAX_HARMONICS];
    coeffs[MAX_HARMONICS - 1] = [10., 5.];
    let settings = Settings {
        cutoff: MAX_CUTOFF,
        points: MAX_POINTS,
        symmetry: 64,
        ..settings()
    };
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(settings).unwrap());
    let result = run(
        &ctx,
        Inertia {
            mean: 1000.,
            coefficients: &coeffs,
        },
        potential(&[]),
        settings,
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(result.spectrum.levels.len(), 257);
    assert_eq!(result.grids[2], 16383);
    close(result.spectrum.levels[0], 0., 1e-11);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn independent_workers_preserve_every_spectrum_and_diagnostic_bit() {
    let once = || {
        let result = run(
            &Ctx::new(),
            Inertia {
                mean: 1000.,
                coefficients: &[[200., 50.]],
            },
            potential(&[]),
            Settings {
                cutoff: 4,
                ..settings()
            },
        )
        .unwrap();
        format!("{result:?}")
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn extreme_energy_scales_preserve_levels_and_dimensionless_thermal_statistics() {
    let ctx = Ctx::new();
    let controls = Settings {
        cutoff: 4,
        ..settings()
    };
    let coefficients = [[Energy::hartree(0.002), Energy::hartree(-0.001)]];
    let reference = run(
        &ctx,
        Inertia {
            mean: 1000.,
            coefficients: &[[200., 50.]],
        },
        potential(&coefficients),
        controls,
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    let thermal = reference.spectrum.thermal(&ctx, 300.).unwrap();
    for scale in [1e-100, 1e100] {
        let coefficients = coefficients.map(|p| p.map(|e| Energy::hartree(e.as_hartree() * scale)));
        let result = run(
            &ctx,
            Inertia {
                mean: 1000. / scale,
                coefficients: &[[200. / scale, 50. / scale]],
            },
            potential(&coefficients),
            Settings {
                energy_tolerance: Energy::hartree(1e-10 * scale),
                ..controls
            },
        )
        .unwrap()
        .into_accepted()
        .unwrap();
        for (a, b) in reference
            .spectrum
            .levels
            .iter()
            .zip(&result.spectrum.levels)
        {
            close(*a, *b / scale, 1e-12);
        }
        let scaled = result.spectrum.thermal(&ctx, 300. * scale).unwrap();
        close(thermal.energy, scaled.energy / scale, 1e-12);
        close(thermal.entropy, scaled.entropy, 1e-12);
        close(thermal.heat_capacity, scaled.heat_capacity, 1e-12);
    }
}

#[test]
fn finite_overflow_and_invalid_potential_release_funded_workspaces() {
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(settings()).unwrap());
    let overflow = [[Energy::hartree(f64::MAX); 2]; 2];
    assert!(run(&ctx, constant(), potential(&overflow), settings()).is_err());
    assert_eq!(ctx.memory().used(), 0);
    for value in [f64::NAN, f64::INFINITY] {
        assert!(
            run(
                &ctx,
                constant(),
                potential(&[[Energy::hartree(value); 2]]),
                settings()
            )
            .is_err()
        );
        assert!(
            run(
                &ctx,
                constant(),
                Fourier {
                    offset: Energy::hartree(value),
                    coefficients: &[]
                },
                settings()
            )
            .is_err()
        );
    }
    assert!(
        run(
            &ctx,
            Inertia {
                mean: f64::MAX,
                coefficients: &[[f64::MAX, 0.]]
            },
            potential(&[]),
            settings()
        )
        .is_err()
    );
    let mut high = [[0.; 2]; 13];
    high[12][0] = 1.;
    assert!(
        run(
            &ctx,
            Inertia {
                mean: 1000.,
                coefficients: &high
            },
            potential(&[]),
            settings()
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}
