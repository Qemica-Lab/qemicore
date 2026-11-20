use super::*;
use crate::{grad::autodiff::analytic_model::Assembly, rohf::Convention};
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::schema::error_term::ConfidenceBasis;

#[test]
fn extended_late_component_cancellation_releases_all_owners() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    struct Cancel {
        ctx: Ctx,
        components: AtomicUsize,
        rhf: bool,
        solved: AtomicBool,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.solved.store(true, Ordering::SeqCst);
            }
            // RHF does not publish component events. Its next radial assembly
            // after SCF belongs to the second Cartesian component.
            if self.rhf
                && self.solved.load(Ordering::SeqCst)
                && p.stage.ends_with("ecp_extended_radial_grid")
            {
                self.components.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
            if let Detail::GradientComponent { atom, axis, .. } = p.detail {
                self.components.fetch_add(1, Ordering::SeqCst);
                if atom == 1 && axis == 0 {
                    self.ctx.cancel_token().cancel();
                }
            }
        }
    }
    for family in 0..4 {
        let base = Ctx::new().with_memory_limit(128 << 20);
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            components: AtomicUsize::new(0),
            rhf: family == 0,
            solved: AtomicBool::new(false),
        });
        let ctx = base.with_progress(sink.clone());
        let (mol, basis, model) = if family == 0 {
            fixture(0, 1)
        } else {
            fixture(-1, 2)
        };
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        let settings = gradient::Settings::default();
        let error = match family {
            0 => gradient::rhf(&ctx, &mol, &basis, &sites, settings).unwrap_err(),
            1 => gradient::uhf(&ctx, &mol, &basis, &sites, settings).unwrap_err(),
            _ => gradient::rohf(
                &ctx,
                &mol,
                &basis,
                &sites,
                settings,
                if family == 2 {
                    Convention::Roothaan
                } else {
                    Convention::Davidson
                },
            )
            .unwrap_err(),
        };
        assert_eq!(error.code(), "CANCELLED");
        assert!(sink.solved.load(Ordering::SeqCst));
        assert_eq!(
            sink.components.load(Ordering::SeqCst),
            if family == 0 { 1 } else { 4 }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn fixture(charge: i32, mult: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let (mol, basis, _) = super::super::tests::fixture(charge, mult);
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        (0..=2)
            .map(|l| {
                ProjectorChannel::new(
                    l,
                    vec![
                        GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                        GaussianTerm::new(0, 65536., 0.02).unwrap(),
                        GaussianTerm::new(0, 0.064, 0.001).unwrap(),
                    ],
                )
                .unwrap()
            })
            .collect(),
    )
    .unwrap();
    (mol, basis, model)
}
fn settings() -> Settings {
    Settings {
        scf: super::super::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..super::super::Settings::default()
        },
        ..Settings::default()
    }
}
fn moved(mol: &Molecule, basis: &BasisSet, seed: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    let mut basis = basis.clone();
    for (atom, d) in mol.atoms.iter_mut().zip(seed) {
        atom.position.x += h * d[0];
        atom.position.y += h * d[1];
        atom.position.z += h * d[2];
    }
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}
fn dot(g: &[[f64; 3]], d: &[[f64; 3]]) -> f64 {
    g.iter()
        .flatten()
        .zip(d.iter().flatten())
        .map(|(g, d)| g * d)
        .sum()
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a:e} != {b:e}, allowance {t:e}");
}

#[test]
fn extended_energies_preserve_actual_hamiltonian_valence_and_native_spin_limits() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for (charge, mult) in [(0, 1), (1, 2), (-1, 2)] {
        let (mol, basis, model) = fixture(charge, mult);
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        assert!(super::super::run_uhf(&ctx, &mol, &basis, &sites, settings().scf).is_err());
        let u = run_uhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
        assert_eq!(u.envelope, settings().envelope);
        assert_eq!(ctx.memory().used(), super::super::RESULT_BYTES);
        super::super::tests::reconstruct(
            &ctx,
            &mol,
            &basis,
            u.result.model(),
            [&u.result.alpha().density, &u.result.beta().density],
            u.result.energy_total(),
        );
        assert_eq!(u.result.model().hamiltonian.effective_charges, [1, 1]);
        assert_eq!(u.result.model().hamiltonian.removed_core_electrons, 10);
        assert_eq!(u.result.budget().basis(), None);
        assert!(!u.result.budget().terms.is_empty());
        assert!(
            u.result
                .budget()
                .terms
                .iter()
                .all(|term| term.basis == ConfidenceBasis::Heuristic)
        );
        assert_eq!(u.result.budget().omitted.len(), 3);
        assert_eq!(mol.atoms[0].z, 11);
        let native = analytic::extended::terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            settings().envelope,
            settings().radial(),
        )
        .unwrap();
        assert_eq!(native.refinement, u.result.model().refinement);
        assert_eq!(
            native.hamiltonian.attraction.as_slice(),
            u.result.model().hamiltonian.attraction.as_slice()
        );
        if mult == 1 {
            let r = run_rhf(&ctx, &mol, &basis, &sites, settings()).unwrap();
            close(r.result.scf.energy_total, u.result.energy_total(), 1e-9);
            let expected =
                analytic_model::solve(&ctx, &mol, &basis, native, settings().scf.scf_controls())
                    .unwrap();
            assert_eq!(
                r.result.scf.energy_total.to_bits(),
                expected.scf.energy_total.to_bits()
            );
        }
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let r = run_rohf(&ctx, &mol, &basis, &sites, settings(), convention).unwrap();
            super::super::tests::reconstruct(
                &ctx,
                &mol,
                &basis,
                r.result.model(),
                [r.result.density_alpha(), r.result.density_beta()],
                r.result.energy_total(),
            );
            assert_eq!(r.result.convention(), convention);
            if charge >= 0 {
                close(r.result.energy_total(), u.result.energy_total(), 1e-9);
            }
        }
        drop(u);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn extended_rhf_gradient_matches_two_step_energies_directional_and_translation() {
    let (mol, basis, model) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let controls = gradient::Settings::default();
    let seed = [[0.2, -0.3, 0.4], [-0.1, 0.6, -0.2]];
    let g = gradient::rhf(&ctx, &mol, &basis, &sites, controls).unwrap();
    let d = gradient::rhf_directional(&ctx, &mol, &basis, &sites, &seed, controls).unwrap();
    assert_eq!(g.envelope, controls.envelope);
    close(dot(&g.result.gradient, &seed), d.result.derivative, 1e-9);
    for h in [2e-4, 1e-4] {
        let (mp, bp) = moved(&mol, &basis, &seed, h);
        let (mm, bm) = moved(&mol, &basis, &seed, -h);
        let ep = run_rhf(&ctx, &mp, &bp, &sites, settings()).unwrap();
        let em = run_rhf(&ctx, &mm, &bm, &sites, settings()).unwrap();
        close(
            d.result.derivative,
            (ep.result.scf.energy_total - em.result.scf.energy_total) / (2. * h),
            1e-6,
        );
    }
    for a in 0..3 {
        close(g.result.gradient[0][a] + g.result.gradient[1][a], 0., 1e-10);
    }
    assert!(
        g.result
            .energy_consistency_change
            .iter()
            .flatten()
            .all(|&x| x < 1e-9)
    );
    assert!(
        g.result
            .reference
            .model
            .refinement
            .iter()
            .all(|r| r.derivative.is_none())
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_spin_gradients_match_two_step_energies_and_keep_result_owners() {
    let (mol, basis, model) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let controls = gradient::Settings::default();
    let seed = [[0.2, -0.3, 0.4], [-0.1, 0.6, -0.2]];
    let g = gradient::uhf(&ctx, &mol, &basis, &sites, controls).unwrap();
    assert_eq!(ctx.memory().used(), 16 << 20);
    let d = gradient::uhf_directional(&ctx, &mol, &basis, &sites, &seed, controls).unwrap();
    close(dot(&g.result.gradient, &seed), d.result.derivative, 1e-9);
    for h in [2e-4, 1e-4] {
        let (mp, bp) = moved(&mol, &basis, &seed, h);
        let (mm, bm) = moved(&mol, &basis, &seed, -h);
        let ep = run_uhf(&ctx, &mp, &bp, &sites, settings()).unwrap();
        let em = run_uhf(&ctx, &mm, &bm, &sites, settings()).unwrap();
        close(
            d.result.derivative,
            (ep.result.energy_total() - em.result.energy_total()) / (2. * h),
            1e-6,
        );
    }
    for a in 0..3 {
        close(g.result.gradient[0][a] + g.result.gradient[1][a], 0., 1e-10);
    }
    drop((g, d));
    assert_eq!(ctx.memory().used(), 0);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let g = gradient::rohf(&ctx, &mol, &basis, &sites, controls, convention).unwrap();
        let d = gradient::rohf_directional(&ctx, &mol, &basis, &sites, &seed, controls, convention)
            .unwrap();
        close(dot(&g.result.gradient, &seed), d.result.derivative, 1e-9);
        for h in [2e-4, 1e-4] {
            let (mp, bp) = moved(&mol, &basis, &seed, h);
            let (mm, bm) = moved(&mol, &basis, &seed, -h);
            let ep = run_rohf(&ctx, &mp, &bp, &sites, settings(), convention).unwrap();
            let em = run_rohf(&ctx, &mm, &bm, &sites, settings(), convention).unwrap();
            close(
                d.result.derivative,
                (ep.result.energy_total() - em.result.energy_total()) / (2. * h),
                1e-6,
            );
        }
        for a in 0..3 {
            close(g.result.gradient[0][a] + g.result.gradient[1][a], 0., 1e-10);
        }
        assert!(
            g.result
                .energy_consistency_change
                .iter()
                .flatten()
                .all(|&x| x < 1e-9)
        );
        drop((g, d));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn extended_spd_derivatives_match_displaced_energy_and_require_pulay() {
    let (mol, base, model) = fixture(0, 1);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(256 << 20);
    let seed = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
    for pure in [false, true] {
        let mut basis = base.clone();
        for l in [1, 2] {
            let mut shell = Shell::new(l, vec![0.6], &[1.], mol.atoms[1].position, 1).unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        let d = gradient::rhf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            gradient::Settings::default(),
        )
        .unwrap();
        for h in [2e-4, 1e-4] {
            let (mp, bp) = moved(&mol, &basis, &seed, h);
            let (mm, bm) = moved(&mol, &basis, &seed, -h);
            let ep = run_rhf(&ctx, &mp, &bp, &sites, settings()).unwrap();
            let em = run_rhf(&ctx, &mm, &bm, &sites, settings()).unwrap();
            close(
                d.result.derivative,
                (ep.result.scf.energy_total - em.result.scf.energy_total) / (2. * h),
                1e-6,
            );
        }
        let terms = analytic::extended::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            settings().envelope,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        let zero = qemicore_tensor::dense::Matrix::zeros(basis.n_functions(), basis.n_functions());
        let incomplete = qemicore_ints::autodiff::rhf_model_lagrangian(
            &ctx,
            &mol,
            &basis,
            &d.result.reference.scf.density,
            &zero,
            &seed,
            &terms.hamiltonian,
        )
        .unwrap();
        assert!((incomplete.derivative - d.result.derivative).abs() > 1e-4);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_local_identity_and_wide_mesh_bits_are_preserved() {
    let (mol, basis, wide) = super::super::tests::fixture(0, 1);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let local = SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), vec![]).unwrap();
    for model in [&local, &wide] {
        let sites = [Site {
            atom: 0,
            potential: model,
        }];
        let controls = gradient::Settings {
            envelope: Envelope {
                exponent_ratio: 65536,
                scaled_displacement: 128,
            },
            ..gradient::Settings::default()
        };
        let old = super::super::gradient::uhf(
            &ctx,
            &mol,
            &basis,
            &sites,
            analytic::wide::DirectionalSettings::default(),
        )
        .unwrap();
        let new = gradient::uhf(&ctx, &mol, &basis, &sites, controls).unwrap();
        assert_eq!(
            old.reference.energy_total().to_bits(),
            new.result.reference.energy_total().to_bits()
        );
        assert_eq!(old.refinement, new.result.refinement);
        assert_eq!(
            old.gradient
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            new.result
                .gradient
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(new.envelope, controls.envelope);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn extended_worker_and_site_order_keep_complete_native_reports() {
    let (mol, basis, model) = fixture(-1, 2);
    let local = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let mut sites = [
        Site {
            atom: 0,
            potential: &model,
        },
        Site {
            atom: 1,
            potential: &local,
        },
    ];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mut previous = None;
    for workers in [1, 2, 8] {
        let g = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                gradient::uhf(&ctx, &mol, &basis, &sites, gradient::Settings::default()).unwrap()
            });
        let snapshot = (
            g.envelope,
            g.result.reference.energy_total().to_bits(),
            g.result
                .gradient
                .iter()
                .flatten()
                .chain(g.result.reference.alpha().density.as_slice())
                .chain(g.result.reference.beta().density.as_slice())
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            g.result.refinement.clone(),
            g.result.reference.model().refinement.clone(),
        );
        if let Some(expected) = &previous {
            assert_eq!(&snapshot, expected);
        }
        previous = Some(snapshot);
        drop(g);
        sites.reverse();
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn extended_controls_rank_and_memory_refusals_release_owners() {
    let (mol, basis, model) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for envelope in [
        Envelope {
            exponent_ratio: 0,
            scaled_displacement: 512,
        },
        Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 512,
        },
        Envelope {
            exponent_ratio: 1 << 20,
            scaled_displacement: 1,
        },
    ] {
        assert!(
            run_uhf(
                &ctx,
                &mol,
                &basis,
                &sites,
                Settings {
                    envelope,
                    ..settings()
                }
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut bad = settings();
    bad.scf.max_iterations = 0;
    assert!(run_uhf(&ctx, &mol, &basis, &sites, bad).is_err());
    bad.scf.max_iterations = 1;
    assert_eq!(
        run_uhf(&ctx, &mol, &basis, &sites, bad).unwrap_err().code(),
        "SCF_NO_CONV"
    );
    assert!(run_rhf(&ctx, &mol, &basis, &sites, settings()).is_err());
    assert!(
        gradient::uhf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[],
            gradient::Settings::default()
        )
        .is_err()
    );
    let mut duplicate = basis.clone();
    duplicate.shells.push(basis.shells[0].clone());
    assert_eq!(
        gradient::uhf(
            &ctx,
            &mol,
            &duplicate,
            &sites,
            gradient::Settings::default()
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
    for limit in [1, 8 << 20, 16 << 20] {
        let low = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            gradient::uhf(&low, &mol, &basis, &sites, gradient::Settings::default())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(low.memory().used(), 0);
    }
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        run_uhf(&ctx, &mol, &basis, &sites, settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn extended_forged_spin_references_never_reach_derivative_publication() {
    let (mol, basis, model) = fixture(-1, 2);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let seed = [[1., 0., 0.], [0.; 3]];
    for change in 0..4 {
        let error = super::super::gradient::directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &seed,
            Assembly::Extended(
                settings().envelope,
                analytic::DirectionalSettings::default(),
            ),
            |terms| {
                let mut state =
                    super::super::solve_uhf(&ctx, &mol, &basis, settings().scf, || Ok(terms))?;
                match change {
                    0 => state.model.hamiltonian.attraction.set(0, 0, 0.),
                    1 => state.model.refinement.clear(),
                    2 => state.model.refinement[0].value.terms[0].change += 1.,
                    _ => state.state.energy_total += 1.,
                }
                Ok(state)
            },
        )
        .unwrap_err();
        if change == 3 {
            assert!(matches!(error, qemicore_common::QError::Numeric { .. }));
        } else {
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        assert!(
            error.to_string().contains(if change == 3 {
                "consistency"
            } else {
                "scf.model.gradient.component"
            }),
            "{error}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
