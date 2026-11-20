use super::*;
use crate::model::{self, tests::fixture};
use qemicore_basis::{
    Shell,
    ecp::{LocalEcp, SemilocalEcp},
};
use qemicore_common::{
    QError,
    ctx::{Progress, ProgressSink},
};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Point;
use qemicore_tensor::dense::Matrix;
use std::sync::{Arc, Mutex};

const SEED: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
const FAMILIES: [Option<Convention>; 3] =
    [None, Some(Convention::Roothaan), Some(Convention::Davidson)];

fn moved(mol: &Molecule, basis: &BasisSet, seed: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    let mut b = basis.clone();
    for (a, d) in m.atoms.iter_mut().zip(seed) {
        a.position = Point::bohr(
            a.position.x + h * d[0],
            a.position.y + h * d[1],
            a.position.z + h * d[2],
        );
    }
    for shell in &mut b.shells {
        shell.center = m.atoms[shell.atom].position;
    }
    (m, b)
}

fn energy(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    family: Option<Convention>,
) -> f64 {
    let controls = settings(wide::Settings::default());
    if let Some(c) = family {
        model::run_rohf(ctx, mol, basis, sites, controls, c)
            .unwrap()
            .energy_total()
    } else {
        model::run_uhf(ctx, mol, basis, sites, controls)
            .unwrap()
            .energy_total()
    }
}

fn derivative(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    family: Option<Convention>,
) -> Result<f64> {
    if let Some(c) = family {
        Ok(rohf_directional(
            ctx,
            mol,
            basis,
            sites,
            &SEED,
            DirectionalSettings::default(),
            c,
        )?
        .derivative)
    } else {
        Ok(uhf_directional(
            ctx,
            mol,
            basis,
            sites,
            &SEED,
            DirectionalSettings::default(),
        )?
        .derivative)
    }
}

fn full(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    family: Option<Convention>,
) -> Result<Vec<[f64; 3]>> {
    if let Some(c) = family {
        let g = rohf(ctx, mol, basis, sites, DirectionalSettings::default(), c)?;
        check_reports(&g);
        Ok(g.gradient.clone())
    } else {
        let g = uhf(ctx, mol, basis, sites, DirectionalSettings::default())?;
        check_reports(&g);
        Ok(g.gradient.clone())
    }
}

fn check_reports<R: Reference>(g: &Gradient<'_, R>) {
    assert!(
        g.reference
            .terms()
            .refinement
            .iter()
            .all(|r| r.derivative.is_none())
    );
    assert!(
        g.energy_consistency_change
            .iter()
            .flatten()
            .all(|x| *x <= 1e-8)
    );
    for (atom, force) in g.forces().iter().enumerate() {
        for (axis, value) in force.iter().enumerate() {
            assert_eq!(value.to_bits(), (-g.gradient[atom][axis]).to_bits());
            for report in &g.refinement[atom][axis] {
                assert!(report.changes.net <= 1e-10);
                assert!(report.changes.term_sum <= 1e-10);
            }
        }
    }
}

#[test]
fn mixed_spin_full_gradients_match_two_step_energy_differences_and_translation() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut gradients = Vec::new();
    for family in FAMILIES {
        let g = full(&ctx, &mol, &basis, &sites, family).unwrap();
        let directional = derivative(&ctx, &mol, &basis, &sites, family).unwrap();
        let dot: f64 = g
            .iter()
            .flatten()
            .zip(SEED.iter().flatten())
            .map(|(g, d)| g * d)
            .sum();
        assert!((dot - directional).abs() < 1e-9);
        for atom in 0..mol.len() {
            for axis in 0..3 {
                let mut seed = vec![[0.; 3]; mol.len()];
                seed[atom][axis] = 1.;
                for h in [2e-4, 1e-4] {
                    let (p, bp) = moved(&mol, &basis, &seed, h);
                    let (m, bm) = moved(&mol, &basis, &seed, -h);
                    let fd = (energy(&ctx, &p, &bp, &sites, family)
                        - energy(&ctx, &m, &bm, &sites, family))
                        / (2. * h);
                    assert!(
                        (fd - g[atom][axis]).abs() < 1e-6,
                        "{family:?} {atom}/{axis}: {fd} vs {}",
                        g[atom][axis]
                    );
                }
            }
        }
        for (a, b) in g[0].iter().zip(&g[1]) {
            assert!((a + b).abs() < 2e-10);
        }
        gradients.push(g);
        assert_eq!(ctx.memory().used(), 0);
    }
    for (a, b) in gradients[1]
        .iter()
        .flatten()
        .zip(gradients[2].iter().flatten())
    {
        assert!((a - b).abs() < 1e-8);
    }
}

#[test]
fn cartesian_and_pure_spd_mixed_spin_directional_derivatives_need_pulay() {
    let (mol, base, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for pure in [false, true] {
        let mut basis = base.clone();
        for l in [1, 2] {
            let mut shell = Shell::new(l, vec![0.6], &[1.], mol.atoms[1].position, 1).unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        for family in FAMILIES {
            let got = derivative(&ctx, &mol, &basis, &sites, family).unwrap();
            for h in [2e-4, 1e-4] {
                let (p, bp) = moved(&mol, &basis, &SEED, h);
                let (m, bm) = moved(&mol, &basis, &SEED, -h);
                let fd = (energy(&ctx, &p, &bp, &sites, family)
                    - energy(&ctx, &m, &bm, &sites, family))
                    / (2. * h);
                assert!(
                    (fd - got).abs() < 1e-6,
                    "{family:?}, pure={pure}: {fd} vs {got}"
                );
            }
        }
        let g = uhf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
        )
        .unwrap();
        let d = wide::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
        )
        .unwrap();
        let zero = Matrix::square(basis.n_functions());
        let without = qemicore_ints::autodiff::uhf_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            g.reference.spins(),
            &zero,
            &SEED,
            &d.hamiltonian,
        )
        .unwrap();
        assert!((without.derivative - g.derivative).abs() > 1e-4);
    }
}

#[test]
fn rohf_physical_multiplier_keeps_cross_blocks_and_ignores_effective_energies() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let mut g = rohf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
            convention,
        )
        .unwrap();
        let d = wide::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
        )
        .unwrap();
        let w = g.reference.weighted(&ctx, &mol, &basis).unwrap();
        g.reference.state.orbital_energies.fill(123.);
        let again = g.reference.weighted(&ctx, &mol, &basis).unwrap();
        assert_eq!(w.as_slice(), again.as_slice());
        let verified = contract(&ctx, &mol, &basis, &g.reference, &SEED, &d, &again)
            .unwrap()
            .0;
        assert_eq!(verified.to_bits(), g.derivative.to_bits());
        let s = qemicore_ints::MdEngine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                qemicore_ints::OneElectronOperator::Overlap,
                qemicore_ints::Derivative::Value,
            )
            .unwrap();
        let c = g.reference.coefficients();
        let mo = c
            .transpose()
            .matmul(&s)
            .unwrap()
            .matmul(&w)
            .unwrap()
            .matmul(&s)
            .unwrap()
            .matmul(c)
            .unwrap();
        assert!(mo.get(0, 1).abs() > 1e-4);
        let mut diagonal = Matrix::square(mo.rows());
        for i in 0..mo.rows() {
            diagonal.set(i, i, mo.get(i, i));
        }
        let wrong = c.matmul(&diagonal).unwrap().matmul(&c.transpose()).unwrap();
        let missing = contract(&ctx, &mol, &basis, &g.reference, &SEED, &d, &wrong)
            .unwrap()
            .0;
        assert!((missing - g.derivative).abs() > 1e-4);
    }
}

#[test]
fn closed_shell_one_electron_and_polarized_limits_match_native_references() {
    let ctx = Ctx::new();
    for (charge, mult) in [(0, 1), (1, 2), (0, 3)] {
        let (mol, basis, ecp) = fixture(charge, mult);
        let sites = [Site {
            atom: 0,
            potential: &ecp,
        }];
        let u = derivative(&ctx, &mol, &basis, &sites, None).unwrap();
        for c in [Convention::Roothaan, Convention::Davidson] {
            let r = derivative(&ctx, &mol, &basis, &sites, Some(c)).unwrap();
            assert!((u - r).abs() < 1e-8);
        }
        if mult == 1 {
            let r = crate::grad::autodiff::analytic_model::wide::directional(
                &ctx,
                &mol,
                &basis,
                &sites,
                &SEED,
                DirectionalSettings::default(),
            )
            .unwrap();
            assert!((u - r.derivative).abs() < 1e-8);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn value_report_hamiltonian_and_energy_identity_guards_refuse_forgery() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let mut g = uhf_directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &SEED,
        DirectionalSettings::default(),
    )
    .unwrap();
    let w = g.reference.weighted(&ctx, &mol, &basis).unwrap();
    for variant in 0..9 {
        let mut d = wide::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
        )
        .unwrap();
        match variant {
            0 => d.hamiltonian.hamiltonian.attraction.set(0, 0, 123.),
            1 => d.hamiltonian.hamiltonian.nuclear_repulsion += 1.,
            2 => d.hamiltonian.hamiltonian.removed_core_electrons += 2,
            3 => d.hamiltonian.hamiltonian.occupation.alpha += 1,
            4 => d.hamiltonian.hamiltonian.effective_charges[0] += 1,
            5 => d.refinement[0].radial_order += 1,
            6 => d.refinement[0].value.net += 1.,
            7 => d.refinement[0].derivative = None,
            _ => d.refinement.clear(),
        }
        assert_eq!(
            contract(&ctx, &mol, &basis, &g.reference, &SEED, &d, &w)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let d = wide::directional_terms(
        &ctx,
        &mol,
        &basis,
        &sites,
        &SEED,
        DirectionalSettings::default(),
    )
    .unwrap();
    g.reference.state.energy_total += 0.01;
    assert_eq!(
        contract(&ctx, &mol, &basis, &g.reference, &SEED, &d, &w)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn worker_site_and_direction_identity_preserve_derivative_bits() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let hydrogen = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let sites = [
        Site {
            atom: 0,
            potential: &ecp,
        },
        Site {
            atom: 1,
            potential: &hydrogen,
        },
    ];
    let mut expected = None;
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                for order in [&sites[..], &[sites[1], sites[0]][..]] {
                    let mut bits = Vec::new();
                    for family in FAMILIES {
                        bits.extend(
                            full(&ctx, &mol, &basis, order, family)
                                .unwrap()
                                .iter()
                                .flatten()
                                .map(|x| x.to_bits()),
                        );
                    }
                    if let Some(expected) = &expected {
                        assert_eq!(&bits, expected);
                    } else {
                        expected = Some(bits);
                    }
                }
            });
    }
    let ctx = Ctx::new();
    let first = uhf_directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &SEED,
        DirectionalSettings::default(),
    )
    .unwrap();
    for scale in [0., -1.] {
        let seed = SEED.map(|d| d.map(|x| scale * x));
        let got = uhf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            DirectionalSettings::default(),
        )
        .unwrap();
        assert_eq!(
            first.reference.energy_total().to_bits(),
            got.reference.energy_total().to_bits()
        );
        assert!((got.derivative - scale * first.derivative).abs() < 1e-12);
    }
}

fn swap_columns(c: &mut Matrix<f64>, a: usize, b: usize) {
    for i in 0..c.rows() {
        let x = c.get(i, a);
        c.set(i, a, c.get(i, b));
        c.set(i, b, x);
    }
}

fn assert_reference_refusal(error: &QError) {
    assert!(matches!(error, QError::InvalidInput { field, .. }
        if field == "scf.model.gradient.reference"));
}

#[test]
fn uhf_density_frame_guard_checks_both_spin_channels() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let mut g = uhf_directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &SEED,
        DirectionalSettings::default(),
    )
    .unwrap();
    let original = g.reference.state.clone();
    for alpha in [true, false] {
        for variant in 0..7 {
            g.reference.state = original.clone();
            let spin = if alpha {
                &mut g.reference.state.alpha
            } else {
                &mut g.reference.state.beta
            };
            match variant {
                0 => swap_columns(&mut spin.coefficients, 0, basis.n_functions() - 1),
                1 => spin
                    .coefficients
                    .set(0, 0, spin.coefficients.get(0, 0) + 0.1),
                2 => spin.coefficients.set(0, 0, f64::NAN),
                3 => spin.density.set(0, 0, spin.density.get(0, 0) + 0.1),
                4 => spin.density.set(0, 0, f64::NAN),
                5 => spin.n_occupied += 1,
                _ => {
                    spin.coefficients = Matrix::zeros(basis.n_functions() - 1, basis.n_functions());
                }
            }
            assert_reference_refusal(
                &g.reference
                    .validate_reference(&ctx, &mol, &basis)
                    .unwrap_err(),
            );
            assert_eq!(ctx.memory().used(), REPORT_BYTES + model::RESULT_BYTES);
        }
    }
    g.reference.state = original;
    g.reference.validate_reference(&ctx, &mol, &basis).unwrap();
    drop(g);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rohf_density_frame_guard_checks_both_conventions_and_occupations() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let mut g = rohf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &SEED,
            DirectionalSettings::default(),
            convention,
        )
        .unwrap();
        let original = g.reference.state.clone();
        for variant in 0..10 {
            g.reference.state = original.clone();
            let state = &mut g.reference.state;
            match variant {
                0 => swap_columns(&mut state.coefficients, 0, basis.n_functions() - 1),
                1 => state
                    .coefficients
                    .set(0, 0, state.coefficients.get(0, 0) + 0.1),
                2 => state.coefficients.set(0, 0, f64::NAN),
                3 => state
                    .density_alpha
                    .set(0, 0, state.density_alpha.get(0, 0) + 0.1),
                4 => state
                    .density_beta
                    .set(0, 0, state.density_beta.get(0, 0) + 0.1),
                5 => state.density_alpha.set(0, 0, f64::NAN),
                6 => state.density_beta.set(0, 0, f64::NAN),
                7 => state.occupation.alpha += 1,
                8 => state.occupation.beta += 1,
                _ => {
                    state.coefficients =
                        Matrix::zeros(basis.n_functions() - 1, basis.n_functions());
                }
            }
            assert_reference_refusal(
                &g.reference
                    .validate_reference(&ctx, &mol, &basis)
                    .unwrap_err(),
            );
            assert_eq!(ctx.memory().used(), REPORT_BYTES + model::RESULT_BYTES);
        }
        g.reference.state = original;
        g.reference.validate_reference(&ctx, &mol, &basis).unwrap();
        drop(g);
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn check_factory_refusals<R: Reference + std::fmt::Debug>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    mut solve: impl FnMut(analytic::Terms) -> Result<R>,
) {
    assert_reference_refusal(
        &directional(
            ctx,
            mol,
            basis,
            sites,
            &SEED,
            Assembly::Wide(DirectionalSettings::default()),
            &mut solve,
        )
        .unwrap_err(),
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_reference_refusal(
        &gradient(
            ctx,
            mol,
            basis,
            sites,
            Assembly::Wide(DirectionalSettings::default()),
            solve,
        )
        .unwrap_err(),
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn derivative_factories_refuse_relabelled_stationary_densities() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let controls = settings(wide::Settings::default());
    check_factory_refusals(&ctx, &mol, &basis, &sites, |terms| {
        let mut r = model::solve_uhf(&ctx, &mol, &basis, controls, || Ok(terms))?;
        swap_columns(&mut r.state.beta.coefficients, 0, basis.n_functions() - 1);
        Ok(r)
    });
    for convention in [Convention::Roothaan, Convention::Davidson] {
        check_factory_refusals(&ctx, &mol, &basis, &sites, |terms| {
            let mut r = model::solve_rohf(&ctx, &mol, &basis, controls, convention, || Ok(terms))?;
            swap_columns(&mut r.state.coefficients, 0, basis.n_functions() - 1);
            Ok(r)
        });
    }
}

#[test]
fn controls_rank_memory_and_pre_cancel_fail_without_retained_results() {
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    let ctx = Ctx::new();
    let mut duplicate = basis.clone();
    duplicate.shells.push(basis.shells[0].clone());
    for family in FAMILIES {
        assert_eq!(
            full(&ctx, &mol, &duplicate, &sites, family)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let bad = DirectionalSettings {
        derivative_tolerance: f64::NAN,
        ..DirectionalSettings::default()
    };
    assert!(uhf(&ctx, &mol, &basis, &sites, bad).is_err());
    assert!(rohf(&ctx, &mol, &basis, &sites, bad, Convention::Roothaan).is_err());
    assert!(
        uhf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[],
            DirectionalSettings::default()
        )
        .is_err()
    );
    for limit in [
        1,
        REPORT_BYTES - 1,
        REPORT_BYTES + model::RESULT_BYTES + model::WORKSPACE_BYTES - 1,
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        for family in FAMILIES {
            assert_eq!(
                full(&ctx, &mol, &basis, &sites, family).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let g = uhf(&ctx, &mol, &basis, &sites, DirectionalSettings::default()).unwrap();
    assert_eq!(ctx.memory().used(), REPORT_BYTES + model::RESULT_BYTES);
    drop(g);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    for family in FAMILIES {
        assert_eq!(
            full(&ctx, &mol, &basis, &sites, family).unwrap_err().code(),
            "CANCELLED"
        );
    }
}

#[test]
fn one_scf_history_and_late_component_cancellation_release_every_reservation() {
    struct Sink {
        ctx: Ctx,
        stop: bool,
        events: Mutex<Vec<Detail>>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            self.events.lock().unwrap().push(p.detail.clone());
            if self.stop
                && matches!(
                    p.detail,
                    Detail::GradientComponent {
                        atom: 1,
                        axis: 0,
                        ..
                    }
                )
            {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, ecp) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &ecp,
    }];
    for family in FAMILIES {
        for stop in [false, true] {
            let base = Ctx::new();
            let sink = Arc::new(Sink {
                ctx: base.clone(),
                stop,
                events: Mutex::new(Vec::new()),
            });
            let ctx = base.with_progress(sink.clone());
            let expected_iterations = if let Some(c) = family {
                let result = rohf(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    DirectionalSettings::default(),
                    c,
                );
                if stop {
                    assert!(matches!(result, Err(QError::Cancelled { .. })));
                    0
                } else {
                    result.unwrap().reference.iterations()
                }
            } else {
                let result = uhf(&ctx, &mol, &basis, &sites, DirectionalSettings::default());
                if stop {
                    assert_eq!(result.unwrap_err().code(), "CANCELLED");
                    0
                } else {
                    result.unwrap().reference.iterations()
                }
            };
            assert_eq!(ctx.memory().used(), 0);
            let events = sink.events.lock().unwrap();
            let steps = events
                .iter()
                .filter(|e| matches!(e, Detail::ScfIteration { .. }))
                .count();
            let components = events
                .iter()
                .filter(|e| matches!(e, Detail::GradientComponent { .. }))
                .count();
            if !stop {
                assert_eq!(steps, usize::try_from(expected_iterations).unwrap());
            }
            assert_eq!(components, if stop { 4 } else { 6 });
        }
    }
}

#[test]
fn later_radial_derivative_refusal_returns_no_partial_gradient() {
    use qemicore_basis::ecp::{GaussianTerm, ProjectorChannel};
    let (mut mol, _, _) = fixture(1, 2);
    mol.atoms[0].position = Point::bohr(0., 0., 0.);
    mol.atoms[1].position = Point::bohr(0., 32., 0.);
    let basis = BasisSet {
        name: "wide open-shell derivative refusal".into(),
        shells: vec![Shell::new(0, vec![16.], &[1.], mol.atoms[1].position, 1).unwrap()],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                [1e6, -1e6]
                    .into_iter()
                    .map(|c| GaussianTerm::new(2, 16. / 65536., c).unwrap())
                    .collect(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let controls = DirectionalSettings {
        value: wide::Settings {
            tolerance: 1e-6,
            max_rounds: 2,
        },
        derivative_tolerance: 1e-13,
    };
    let transverse = [[1., 0., 0.], [0.; 3]];
    uhf_directional(&ctx, &mol, &basis, &sites, &transverse, controls).unwrap();
    let error = uhf(&ctx, &mol, &basis, &sites, controls).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("radial refinement"));
    for convention in [Convention::Roothaan, Convention::Davidson] {
        rohf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &transverse,
            controls,
            convention,
        )
        .unwrap();
        let error = rohf(&ctx, &mol, &basis, &sites, controls, convention).unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert!(error.to_string().contains("radial refinement"));
    }
    assert_eq!(ctx.memory().used(), 0);
}
