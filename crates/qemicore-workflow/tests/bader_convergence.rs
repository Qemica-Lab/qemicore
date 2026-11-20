//! Supplied native densities: independent refinement, honest limits and admission.
use qemicore_basis::BasisSet;
use qemicore_common::{QError, ctx::Ctx, schema::bader::BaderSpec, units::Length};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::bader::{
    self,
    convergence::{self, Settings, Stop},
};

fn system(open: bool) -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::xyz::parse(
        if open { "H 0 0 0" } else { "He 0 0 0" },
        0,
        if open { 2 } else { 1 },
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut density = Matrix::square(1);
    density.set(0, 0, if open { 1. } else { 2. });
    (mol, basis, density)
}

fn settings() -> Settings {
    Settings {
        initial: BaderSpec {
            spacing: Length::bohr(0.6),
            padding: Length::bohr(2.4),
            association_radius: Length::bohr(0.6),
        },
        // Deliberately loose stopping controls to test the verdict separately
        // from the independent fine-grid numerical gates below.
        population_tolerance: 0.5,
        count_tolerance: 0.5,
        expansion_cells: 2,
        max_rounds: 1,
        consecutive_rounds: 1,
    }
}

#[test]
fn supplied_density_refinement_preserves_raw_evidence_and_fixed_grid_results() {
    let (mol, basis, density) = system(false);
    let ctx = Ctx::new();
    let settings = settings();
    let baseline = bader::charges(&ctx, &mol, &basis, &density, None, settings.initial).unwrap();
    let result = convergence::analyze(&ctx, &mol, &basis, &density, None, settings).unwrap();
    assert_eq!(result.stop, Stop::Converged);
    assert_eq!(result.method, convergence::METHOD);
    assert_eq!(result.history.len(), 1);
    let round = &result.history[0];
    assert!(round.passed);
    assert_eq!(round.samples[0].charges, baseline.charges);
    assert_eq!(
        round.samples[0].electron_difference.to_bits(),
        baseline.electron_difference.to_bits()
    );
    assert_eq!(round.samples[3].charges, result.data.charges);
    assert_eq!(result.data.counts, [26; 3]);
    assert_eq!(result.data.spacing_bohr.to_bits(), 0.3_f64.to_bits());
    assert!(
        result.data.electron_difference.abs() < 2e-3,
        "{:?}",
        result.data
    );
    assert!(result.data.partition_difference.abs() < 2e-12);
    assert_eq!(result.data.basins.len(), 1);
    assert!(result.data.charges[0].unwrap().abs() < 2e-3);
    assert!(ctx.memory().used() >= 1 << 20);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        baseline,
        bader::charges(&ctx, &mol, &basis, &density, None, settings.initial).unwrap()
    );
}

#[test]
fn strict_tolerances_and_unresolved_atoms_are_not_reported_as_converged() {
    let (mol, basis, density) = system(false);
    let ctx = Ctx::new();
    for unresolved in [false, true] {
        let mut settings = settings();
        if unresolved {
            settings.initial.association_radius = Length::bohr(1e-8);
        } else {
            settings.count_tolerance = 1e-14;
            settings.population_tolerance = 1e-14;
        }
        let result = convergence::analyze(&ctx, &mol, &basis, &density, None, settings).unwrap();
        assert_eq!(result.stop, Stop::RoundLimit);
        assert!(!result.history[0].passed);
        if unresolved {
            assert!(result.data.charges[0].is_none());
        }
        assert!(result.data.electrons > 0.);
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn spin_evidence_and_retained_results_are_thread_deterministic() {
    let (mol, basis, density) = system(true);
    let beta = Matrix::square(1);
    let mut previous = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let pair = pool.install(|| {
            let ctx = Ctx::new();
            let r = convergence::analyze(
                &ctx,
                &mol,
                &basis,
                &density,
                Some((&density, &beta)),
                settings(),
            )
            .unwrap();
            assert_eq!(r.stop, Stop::Converged);
            for s in &r.history[0].samples {
                assert_eq!(
                    s.electron_difference.to_bits(),
                    s.spin_difference.unwrap().to_bits()
                );
            }
            assert!(r.history[0].spin_changes.is_some());
            (r.data.clone(), r.history.clone())
        });
        if let Some(p) = &previous {
            assert_eq!(p, &pair);
        }
        previous = Some(pair);
    }
}

#[test]
fn controls_and_exact_workspace_admission_do_not_change_the_schedule() {
    let (mol, basis, density) = system(false);
    let settings = settings();
    for fault in 0..8 {
        let mut bad = settings;
        match fault {
            0 => bad.population_tolerance = 0.,
            1 => bad.count_tolerance = f64::NAN,
            2 => bad.expansion_cells = 0,
            3 => bad.max_rounds = 9,
            4 => bad.consecutive_rounds = 0,
            5 => bad.consecutive_rounds = 2,
            6 => bad.expansion_cells = usize::MAX,
            _ => bad.initial.spacing = Length::bohr(1e-6),
        }
        assert!(convergence::workspace_bytes(&Ctx::new(), &mol, 1, bad).is_err());
    }
    let bytes = convergence::workspace_bytes(&Ctx::new(), &mol, 1, settings).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        convergence::analyze(&short, &mol, &basis, &density, None, settings),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = convergence::analyze(&exact, &mol, &basis, &density, None, settings).unwrap();
    assert_eq!(result.stop, Stop::Converged);
    drop(result);
    assert_eq!(exact.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        convergence::analyze(&cancelled, &mol, &basis, &density, None, settings),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn consecutive_rounds_and_later_grid_limits_retain_only_complete_evidence() {
    let (mol, basis, density) = system(true);
    let ctx = Ctx::new();
    let mut controls = settings();
    controls.initial.spacing = Length::bohr(0.75);
    controls.initial.padding = Length::bohr(2.25);
    controls.expansion_cells = 1;
    controls.max_rounds = 2;
    controls.consecutive_rounds = 2;
    let result = convergence::analyze(&ctx, &mol, &basis, &density, None, controls).unwrap();
    assert_eq!(result.stop, Stop::Converged);
    assert_eq!(result.history.len(), 2);
    assert!(result.history.iter().all(|r| r.passed));
    assert_eq!(result.history[0].samples[3], result.history[1].samples[0]);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);

    controls.initial.spacing = Length::bohr(1.);
    controls.initial.padding = Length::bohr(12.);
    controls.expansion_cells = 2;
    controls.max_rounds = 8;
    controls.population_tolerance = 1e-30;
    controls.count_tolerance = 1e-30;
    let result = convergence::analyze(&ctx, &mol, &basis, &density, None, controls).unwrap();
    assert!(matches!(result.stop, Stop::GridLimit(_)));
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.data.counts, [58; 3]);
    assert_eq!(result.history[0].samples[3].charges, result.data.charges);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_cancellation_after_a_completed_grid_does_not_return_partial_convergence() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("bader/convergence")
                && p.iteration == Some(1)
                && p.fraction.is_none()
            {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, density) = system(false);
    let ctx = Ctx::new();
    let ctx = ctx.clone().with_progress(Arc::new(Cancel(ctx)));
    assert!(matches!(
        convergence::analyze(&ctx, &mol, &basis, &density, None, settings()),
        Err(QError::Cancelled { .. })
    ));
    assert!(ctx.cancel_token().is_cancelled());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn two_center_populations_and_opposite_local_spins_refine_against_analytic_half_spaces() {
    use qemicore_basis::Shell;
    use qemicore_mol::{Atom, Point};

    // Normalized s orbitals exp(-2 |r-R|^2), centered at +/-1 Bohr.
    // One alpha electron occupies the left orbital, one beta the right.
    // The total density has two attraction basins divided exactly by x=0:
    // each contains one electron, and their spins are +/-erf(2). This is a
    // supplied-density oracle, not a claim about a self-consistent H2 state.
    let exact_spin = 1. - qemicore_tensor::special::erfc(2.0);
    let ctx = Ctx::new();
    for axis in 0..3 {
        let atoms = [-1., 1.]
            .into_iter()
            .map(|coordinate| {
                let mut p = [0.; 3];
                p[axis] = coordinate;
                Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap()
            })
            .collect();
        let mol = Molecule::new(atoms, 0, 1).unwrap();
        let basis = BasisSet {
            name: "analytic-two-center-gaussians".into(),
            shells: mol
                .atoms
                .iter()
                .enumerate()
                .map(|(i, atom)| Shell::new(0, vec![2.], &[1.], atom.position, i).unwrap())
                .collect(),
        };
        let mut density = Matrix::square(2);
        density.set(0, 0, 1.);
        density.set(1, 1, 1.);
        let mut alpha = Matrix::square(2);
        alpha.set(0, 0, 1.);
        let mut beta = Matrix::square(2);
        beta.set(1, 1, 1.);
        let mut errors = Vec::new();
        for (spacing, expansion_cells) in [(0.5, 2), (0.25, 4)] {
            let controls = Settings {
                initial: BaderSpec {
                    spacing: Length::bohr(spacing),
                    padding: Length::bohr(1.5),
                    association_radius: Length::bohr(0.5),
                },
                population_tolerance: 0.01,
                count_tolerance: 0.002,
                expansion_cells,
                max_rounds: 1,
                consecutive_rounds: 1,
            };
            let result = convergence::analyze(
                &ctx,
                &mol,
                &basis,
                &density,
                Some((&alpha, &beta)),
                controls,
            )
            .unwrap();
            assert_eq!(result.stop, Stop::Converged, "axis {axis}: {result:?}");
            assert_eq!(result.data.basins.len(), 2);
            assert!(result.data.basins.iter().all(|b| b.atom.is_some()));
            // Final spacing <=0.25 and transverse faces >=2.625 Bohr give
            // negligible Gaussian quadrature/tail error in the total counts.
            // The spin half-space has an O(h^2) boundary discretization error:
            // the equally dense samples at +/-h/2 form one mixed plateau.
            assert!(result.data.electron_difference.abs() < 1e-9);
            assert!(result.data.partition_difference.abs() < 2e-12);
            assert!(result.data.charges.iter().all(|q| q.unwrap().abs() < 1e-9));
            let spin = result.data.spin.as_ref().unwrap();
            let left = spin[0].unwrap();
            let right = spin[1].unwrap();
            assert!((left + right).abs() < 2e-12);
            assert!(result.data.integrated_spin.unwrap().abs() < 2e-12);
            let discrete_spin = half_space_spin(&result.history[0].samples[3], axis);
            assert!((left - discrete_spin).abs() < 2e-12);
            let error = (left - exact_spin).abs().max((right + exact_spin).abs());
            // At h=0.25 the omitted half-slab contributes about 0.0114
            // electrons, larger than ordinary midpoint error. Include it in
            // this pre-run continuum gate; do not mistake plateau mixing for
            // exact half-space quadrature. Halving h must reduce that error.
            assert!(error < 0.02, "axis {axis}, spacing {spacing}: {error}");
            errors.push(error);
            drop(result);
            assert_eq!(ctx.memory().used(), 0);
        }
        assert!(errors[1] < 0.4 * errors[0], "axis {axis}: {errors:?}");
    }
}

#[test]
fn unequal_populations_refine_against_an_independently_located_basin_boundary() {
    use qemicore_basis::Shell;
    use qemicore_mol::{Atom, Point};

    // rho = (4/pi)^(3/2) exp(-4(y^2+z^2)) *
    //       [1.5 exp(-4(x+1)^2) + 0.5 exp(-4(x-1)^2)].
    // The transverse factor makes the attraction-basin boundary a plane.
    // Its x coordinate is the middle stationary point, not the atom midpoint:
    // ln(3) + ln(1+x) - ln(1-x) - 16x = 0.
    // Locate it independently of sampled densities and basin propagation.
    let equation = |x: f64| 3_f64.ln() + x.ln_1p() - (-x).ln_1p() - 16. * x;
    let (mut lower, mut upper) = (0., 0.25);
    assert!(equation(lower) > 0. && equation(upper) < 0.);
    for _ in 0..60 {
        let middle = 0.5 * (lower + upper);
        if equation(middle) > 0. {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let boundary = 0.5 * (lower + upper);
    assert!(equation(boundary).abs() < 2e-15);
    let left_fraction = 0.5 * qemicore_tensor::special::erfc(-2. * (boundary + 1.));
    let right_fraction = 0.5 * qemicore_tensor::special::erfc(-2. * (boundary - 1.));
    let left_population = 1.5 * left_fraction + 0.5 * right_fraction;
    let exact_charges = [1. - left_population, left_population - 1.];
    // alpha occupies the left orbital; beta is an equal mixture of both.
    // There is zero global spin but unequal, nonzero local spin populations.
    let left_spin = 0.5 * (left_fraction - right_fraction);
    let exact_spins = [left_spin, -left_spin];
    assert!(exact_charges[0] < -0.49 && exact_spins[0] > 0.49);

    let ctx = Ctx::new();
    for axis in 0..3 {
        let atoms = [-1., 1.]
            .into_iter()
            .map(|coordinate| {
                let mut p = [0.; 3];
                p[axis] = coordinate;
                Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap()
            })
            .collect();
        let mol = Molecule::new(atoms, 0, 1).unwrap();
        let basis = BasisSet {
            name: "analytic-unequal-two-center-gaussians".into(),
            shells: mol
                .atoms
                .iter()
                .enumerate()
                .map(|(i, atom)| Shell::new(0, vec![2.], &[1.], atom.position, i).unwrap())
                .collect(),
        };
        let mut density = Matrix::square(2);
        density.set(0, 0, 1.5);
        density.set(1, 1, 0.5);
        let mut alpha = Matrix::square(2);
        alpha.set(0, 0, 1.);
        let mut beta = Matrix::square(2);
        beta.set(0, 0, 0.5);
        beta.set(1, 1, 0.5);
        let mut errors = Vec::new();
        for (spacing, expansion_cells) in [(0.5, 2), (0.25, 4)] {
            let controls = Settings {
                initial: BaderSpec {
                    spacing: Length::bohr(spacing),
                    padding: Length::bohr(1.5),
                    association_radius: Length::bohr(0.5),
                },
                population_tolerance: 0.05,
                count_tolerance: 0.002,
                expansion_cells,
                max_rounds: 1,
                consecutive_rounds: 1,
            };
            let result = convergence::analyze(
                &ctx,
                &mol,
                &basis,
                &density,
                Some((&alpha, &beta)),
                controls,
            )
            .unwrap();
            assert_eq!(result.stop, Stop::Converged, "axis {axis}: {result:?}");
            assert_eq!(result.data.basins.len(), 2);
            assert!(result.data.electron_difference.abs() < 1e-9);
            assert!(result.data.partition_difference.abs() < 2e-12);
            assert!(result.data.integrated_spin.unwrap().abs() < 2e-12);
            let spins = result.data.spin.as_ref().unwrap();
            let mut error = 0_f64;
            for atom in 0..2 {
                error = error.max((result.data.charges[atom].unwrap() - exact_charges[atom]).abs());
                error = error.max((spins[atom].unwrap() - exact_spins[atom]).abs());
            }
            // Predeclared continuum gates, independent of the controller's
            // measured-change tolerance. No rescaling or imposed symmetry.
            assert!(error < 0.04, "axis {axis}, spacing {spacing}: {error}");
            errors.push(error);
            drop(result);
            assert_eq!(ctx.memory().used(), 0);
        }
        assert!(errors[1] < 0.7 * errors[0], "axis {axis}: {errors:?}");
        assert!(errors[1] < 0.015, "axis {axis}: {errors:?}");
    }
}

fn half_space_spin(sample: &convergence::Sample, axis: usize) -> f64 {
    // Independent separable finite-grid oracle. All samples strictly left of
    // the central plateau drain left; its opposite spin values cancel before
    // flux propagation. Uses neither AO sampling nor partition/flux code.
    // The final subdivided grids have even counts and exactly dyadic geometry.
    let h = sample.spacing_bohr;
    let mut integrals = [0.; 3];
    for (dimension, integral) in integrals.iter_mut().enumerate() {
        assert!(sample.counts[dimension].is_multiple_of(2));
        for i in 0..sample.counts[dimension] {
            let x =
                sample.bounds_bohr[0][dimension] + h * (f64::from(u32::try_from(i).unwrap()) + 0.5);
            if dimension != axis {
                *integral += h * (-4. * x * x).exp();
            } else if x < -h / 2. {
                *integral += h * ((-4. * (x + 1.).powi(2)).exp() - (-4. * (x - 1.).powi(2)).exp());
            }
        }
    }
    (4. / std::f64::consts::PI).powf(1.5) * integrals[0] * integrals[1] * integrals[2]
}

#[test]
fn molecular_hydrogen_refinement_matches_analytic_box_integrals_and_equal_basins() {
    use qemicore_mol::{Atom, Point};
    use qemicore_scf::{rhf, stability};

    let ctx = Ctx::new();
    for axis in 0..3 {
        // Dyadic geometry makes every box symmetric, before and after refinement.
        let atoms = [-0.75, 0.75]
            .into_iter()
            .map(|coordinate| {
                let mut p = [0.; 3];
                p[axis] = coordinate;
                Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap()
            })
            .collect();
        let mol = Molecule::new(atoms, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = rhf::run(
            &ctx,
            &mol,
            &basis,
            &qemicore_ints::MdEngine,
            rhf::ScfSettings {
                convergence: 1e-12,
                stability: stability::StabilitySettings {
                    mode: stability::StabilityMode::Off,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let controls = Settings {
            initial: BaderSpec {
                spacing: Length::bohr(0.5),
                padding: Length::bohr(4.),
                association_radius: Length::bohr(0.5),
            },
            population_tolerance: 0.002,
            count_tolerance: 0.002,
            expansion_cells: 2,
            max_rounds: 1,
            consecutive_rounds: 1,
        };
        // Independent primitive-product integration, not sampled AO density
        // or basin reconstruction. The all-space check pins normalization.
        let all_space = s_density_integral(&basis, &reference.density, None);
        assert!((all_space - 2.).abs() < 2e-12);
        let result =
            convergence::analyze(&ctx, &mol, &basis, &reference.density, None, controls).unwrap();
        assert_eq!(result.stop, Stop::Converged, "axis {axis}: {result:?}");
        let samples = &result.history[0].samples;
        let exact = samples
            .each_ref()
            .map(|sample| s_density_integral(&basis, &reference.density, Some(sample.bounds_bohr)));
        for (sample, exact) in samples.iter().zip(exact) {
            let sampled = 2. + sample.electron_difference;
            assert!((sampled - exact).abs() < 2e-3);
            assert!((sample.charges[0].unwrap() - sample.charges[1].unwrap()).abs() < 2e-12);
            assert!(sample.partition_difference.abs() < 2e-12);
            assert_eq!(sample.unassigned_basins, 0);
        }
        // Refinement keeps the integration domain; expansion reduces the
        // independently measured Gaussian tail. Neither is renormalization.
        assert!((exact[0] - exact[1]).abs() < 2e-12);
        assert!((exact[2] - exact[3]).abs() < 2e-12);
        assert!(exact[2] > exact[0]);
        assert!((2. - exact[3]).abs() < 2e-4);
        assert!((result.data.electrons - exact[3]).abs() < 2e-4);
        assert!(result.data.charges.iter().all(|q| q.unwrap().abs() < 2e-4));
        assert_eq!(result.data.basins.len(), 2);
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn s_density_integral(
    basis: &BasisSet,
    density: &Matrix<f64>,
    bounds: Option<[[f64; 3]; 2]>,
) -> f64 {
    let mut total = 0.;
    for (i, a) in basis.shells.iter().enumerate() {
        assert_eq!(a.l, 0);
        let ca = [a.center.x, a.center.y, a.center.z];
        for (j, b) in basis.shells.iter().enumerate() {
            assert_eq!(b.l, 0);
            let cb = [b.center.x, b.center.y, b.center.z];
            for (&alpha, &wa) in a.exponents.iter().zip(&a.coefficients) {
                for (&beta, &wb) in b.exponents.iter().zip(&b.coefficients) {
                    let p = alpha + beta;
                    let mut value = density.get(i, j) * wa * wb;
                    for axis in 0..3 {
                        let center = (alpha * ca[axis] + beta * cb[axis]) / p;
                        value *= (-alpha * beta / p * (ca[axis] - cb[axis]).powi(2)).exp()
                            * (std::f64::consts::PI / p).sqrt();
                        if let Some(bounds) = bounds {
                            value *= 0.5
                                * (qemicore_tensor::special::erfc(
                                    p.sqrt() * (bounds[0][axis] - center),
                                ) - qemicore_tensor::special::erfc(
                                    p.sqrt() * (bounds[1][axis] - center),
                                ));
                        }
                    }
                    total += value;
                }
            }
        }
    }
    total
}
