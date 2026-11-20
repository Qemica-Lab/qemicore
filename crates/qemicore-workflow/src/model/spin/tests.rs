use super::*;
use qemicore_basis::{
    Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::sync::{Arc, Mutex};

const FAMILIES: [Family; 3] = [
    Family::Uhf,
    Family::Rohf(Convention::Roothaan),
    Family::Rohf(Convention::Davidson),
];
const RETAINED: u64 = 16 << 20;

fn fixture(charge: i32, multiplicity: u32) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        charge,
        multiplicity,
    )
    .unwrap();
    let basis = BasisSet {
        name: "owned synthetic spin model".into(),
        shells: vec![
            Shell::new(0, vec![0.7], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.2], &[1.], mol.atoms[0].position, 0).unwrap(),
            Shell::new(0, vec![0.8], &[1.], mol.atoms[1].position, 1).unwrap(),
        ],
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, model)
}

fn surface(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    family: Family,
) -> Surface {
    Surface::new(
        ctx,
        mol,
        basis,
        &[Site {
            atom: 0,
            potential: model,
        }],
        wide::DirectionalSettings::default(),
        family,
    )
    .unwrap()
}

fn bits(state: &State<'_>) -> Vec<u64> {
    std::iter::once(state.energy_total())
        .chain(state.gradient().iter().flatten().copied())
        .map(f64::to_bits)
        .collect()
}

#[test]
fn owned_mixed_spin_spd_surface_matches_native_values_and_reports() {
    let (mut mol, mut basis, model) = fixture(-1, 2);
    for (l, pure) in [(1, false), (2, true)] {
        let mut shell = Shell::new(l, vec![0.6], &[1.], mol.atoms[1].position, 1).unwrap();
        shell.pure = pure;
        basis.shells.push(shell);
    }
    let ctx = Ctx::new().with_memory_limit(256 << 20);
    let surfaces = FAMILIES.map(|f| surface(&ctx, &mol, &basis, &model, f));
    let original = basis.clone();
    basis.shells[0].coefficients[0] = 123.;
    mol.atoms[1].position = Point::bohr(1.5, 0.2, -0.3);
    for s in surfaces {
        let moved = s.definition.basis_at(&mol).unwrap();
        for (a, b) in moved.shells.iter().zip(&original.shells) {
            assert_eq!(a.atom, b.atom);
            assert_eq!(a.l, b.l);
            assert_eq!(a.pure, b.pure);
            assert_eq!(a.exponents, b.exponents);
            assert_eq!(a.coefficients, b.coefficients);
            assert_eq!(a.center, mol.atoms[a.atom].position);
        }
        let got = s.evaluate(&ctx, &mol).unwrap();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }];
        let want = match s.family() {
            Family::Uhf => State::Uhf(gradient::uhf(&ctx, &mol, &moved, &sites, s.radial).unwrap()),
            Family::Rohf(c) => {
                State::Rohf(gradient::rohf(&ctx, &mol, &moved, &sites, s.radial, c).unwrap())
            }
        };
        assert_eq!(bits(&got), bits(&want));
        match (&got, &want) {
            (State::Uhf(a), State::Uhf(b)) => {
                assert_eq!(a.refinement, b.refinement);
                assert_eq!(a.energy_consistency_change, b.energy_consistency_change);
                assert_eq!(a.reference.model().hamiltonian.removed_core_electrons, 10);
            }
            (State::Rohf(a), State::Rohf(b)) => {
                assert_eq!(a.refinement, b.refinement);
                assert_eq!(a.energy_consistency_change, b.energy_consistency_change);
                assert_eq!(a.reference.model().hamiltonian.removed_core_electrons, 10);
            }
            _ => panic!("spin family changed"),
        }
        assert_eq!(ctx.memory().used(), 2 * RETAINED);
        drop((got, want));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn spin_limits_and_forces_keep_native_occupations() {
    let ctx = Ctx::new();
    for (charge, mult, expected) in [
        (1, 2, [1, 0]),
        (0, 1, [1, 1]),
        (0, 3, [2, 0]),
        (-1, 2, [2, 1]),
    ] {
        let (mol, basis, model) = fixture(charge, mult);
        for family in FAMILIES {
            let s = surface(&ctx, &mol, &basis, &model, family);
            let got = s.evaluate(&ctx, &mol).unwrap();
            let occ = match &got {
                State::Uhf(g) => g.reference.occupation(),
                State::Rohf(g) => g.reference.occupation(),
            };
            assert_eq!([occ.alpha, occ.beta], expected);
            for (g, f) in got
                .gradient()
                .iter()
                .flatten()
                .zip(got.forces().iter().flatten())
            {
                assert_eq!((-g).to_bits(), f.to_bits());
            }
            assert_eq!(ctx.memory().used(), RETAINED);
            drop(got);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn one_electron_optimization_restarts_and_reconverges_in_each_family() {
    let (mol, basis, model) = fixture(1, 2);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let s = surface(&ctx, &mol, &basis, &model, family);
        let limited = s
            .optimize(
                &ctx,
                &mol,
                Settings {
                    max_cycles: 1,
                    ..Settings::default()
                },
                &[],
            )
            .unwrap();
        assert!(!limited.optimization.converged);
        super::super::verify_final(&limited.optimization, &limited.final_state).unwrap();
        let start = limited.optimization.molecule.clone();
        let energy = limited.optimization.energy;
        drop(limited);
        assert_eq!(ctx.memory().used(), 0);
        let resumed = s.optimize(&ctx, &start, Settings::default(), &[]).unwrap();
        assert!(resumed.optimization.converged);
        assert!(resumed.optimization.energy < energy);
        super::super::verify_final(&resumed.optimization, &resumed.final_state).unwrap();
        assert_eq!(ctx.memory().used(), RETAINED);
        drop(resumed);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn mixed_spin_constraints_and_exact_final_state_checks() {
    let (mol, basis, model) = fixture(-1, 2);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let s = surface(&ctx, &mol, &basis, &model, family);
        let held = Constraint::Bond {
            atoms: [0, 1],
            target: 1.8,
        };
        let mut got = s
            .optimize(&ctx, &mol, Settings::default(), &[held])
            .unwrap();
        assert!(got.optimization.converged);
        assert!((held.value(&got.optimization.molecule) - 1.8).abs() < 1e-10);
        assert!(
            got.final_state
                .gradient()
                .iter()
                .flatten()
                .any(|g| g.abs() > 1e-3)
        );
        super::super::verify_final(&got.optimization, &got.final_state).unwrap();
        match &mut got.final_state {
            State::Uhf(g) => g.gradient[0][0] += 1.,
            State::Rohf(g) => g.gradient[0][0] += 1.,
        }
        assert_eq!(
            super::super::verify_final(&got.optimization, &got.final_state)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn identity_controls_rank_and_resource_refusals_release() {
    let (mol, basis, model) = fixture(-1, 2);
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for family in FAMILIES {
        let s = surface(&ctx, &mol, &basis, &model, family);
        for mutation in 0..6 {
            let mut bad = mol.clone();
            match mutation {
                0 => bad.atoms.clear(),
                1 => bad.atoms[0].z = 1,
                2 => bad.charge = 1,
                3 => bad.multiplicity = 4,
                4 => bad.atoms[0].position.x = f64::NAN,
                _ => bad.atoms[1].position.z = 10000.,
            }
            assert!(s.evaluate(&ctx, &bad).is_err());
            assert!(s.optimize(&ctx, &bad, Settings::default(), &[]).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
        for cycles in [0, 257] {
            assert_eq!(
                s.optimize(
                    &ctx,
                    &mol,
                    Settings {
                        max_cycles: cycles,
                        ..Settings::default()
                    },
                    &[]
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        let invalid = [Constraint::Bond {
            atoms: [0, 2],
            target: 1.8,
        }];
        assert_eq!(
            s.optimize(&ctx, &mol, Settings::default(), &invalid)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        for limit in [1, SURFACE_WORKSPACE_BYTES + RETAINED - 1, 32 << 20] {
            let limited = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                s.evaluate(&limited, &mol).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(
                s.optimize(&limited, &mol, Settings::default(), &[])
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(limited.memory().used(), 0);
        }
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            s.evaluate(&cancelled, &mol).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(
            s.optimize(&cancelled, &mol, Settings::default(), &[])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let mut duplicate = basis.clone();
        duplicate.shells.push(basis.shells[0].clone());
        let projected = surface(&ctx, &mol, &duplicate, &model, family);
        assert_eq!(
            projected.evaluate(&ctx, &mol).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn worker_and_site_order_keep_surface_bits() {
    let (mol, basis, model) = fixture(-1, 2);
    let hydrogen = SemilocalEcp::new(LocalEcp::new(1, 0, vec![]).unwrap(), vec![]).unwrap();
    let sites = [
        Site {
            atom: 0,
            potential: &model,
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
                    let mut values = Vec::new();
                    for family in FAMILIES {
                        let s = Surface::new(
                            &ctx,
                            &mol,
                            &basis,
                            order,
                            wide::DirectionalSettings::default(),
                            family,
                        )
                        .unwrap();
                        values.extend(bits(&s.evaluate(&ctx, &mol).unwrap()));
                        assert_eq!(ctx.memory().used(), 0);
                    }
                    if let Some(expected) = &expected {
                        assert_eq!(&values, expected);
                    } else {
                        expected = Some(values);
                    }
                }
            });
    }
}

#[test]
fn constructor_validates_radial_occupation_sites_and_retains_no_context() {
    let (mol, basis, model) = fixture(-1, 2);
    for family in FAMILIES {
        for variant in 0..5 {
            let ctx = Ctx::new();
            let mut radial = wide::DirectionalSettings::default();
            match variant {
                0 => radial.derivative_tolerance = f64::NAN,
                1 => radial.value.tolerance = 0.,
                2 => radial.value.max_rounds = 0,
                3 => radial.value.max_rounds = 3,
                _ => radial.derivative_tolerance = 1.,
            }
            assert!(
                Surface::new(
                    &ctx,
                    &mol,
                    &basis,
                    &[Site {
                        atom: 0,
                        potential: &model
                    }],
                    radial,
                    family
                )
                .is_err()
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new();
        let sites = [Site {
            atom: 0,
            potential: &model,
        }; 2];
        assert!(
            Surface::new(
                &ctx,
                &mol,
                &basis,
                &sites,
                wide::DirectionalSettings::default(),
                family
            )
            .is_err()
        );
        let (empty, empty_basis, empty_model) = fixture(2, 1);
        assert!(
            Surface::new(
                &ctx,
                &empty,
                &empty_basis,
                &[Site {
                    atom: 0,
                    potential: &empty_model
                }],
                wide::DirectionalSettings::default(),
                family
            )
            .is_err()
        );
        let (full, full_basis, full_model) = fixture(-5, 8);
        assert!(
            Surface::new(
                &ctx,
                &full,
                &full_basis,
                &[Site {
                    atom: 0,
                    potential: &full_model
                }],
                wide::DirectionalSettings::default(),
                family
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
        let s = surface(&Ctx::new(), &mol, &basis, &model, family);
        let g = s.evaluate(&ctx, &mol).unwrap();
        assert_eq!(ctx.memory().used(), RETAINED);
        drop(g);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn final_state_borrows_caller_and_live_cancellation_cleans_both_contexts() {
    struct Sink {
        ctx: Ctx,
        stop: Option<bool>,
        samples: Mutex<Vec<(String, u64)>>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if let Detail::GradientComponent { atom, axis, .. } = p.detail {
                self.samples
                    .lock()
                    .unwrap()
                    .push((p.stage.clone(), self.ctx.memory().used()));
                let final_state = p.stage == "root";
                if self.stop == Some(final_state) && atom == 1 && axis == 0 {
                    self.ctx.cancel_token().cancel();
                }
            }
        }
    }
    let (mol, basis, model) = fixture(-1, 2);
    let held = Constraint::Bond {
        atoms: [0, 1],
        target: mol.atoms[0].position.distance(&mol.atoms[1].position),
    };
    for family in FAMILIES {
        for stop in [None, Some(false), Some(true)] {
            let base = Ctx::new().with_memory_limit(128 << 20);
            let sink = Arc::new(Sink {
                ctx: base.clone(),
                stop,
                samples: Mutex::new(Vec::new()),
            });
            let ctx = base.with_progress(sink.clone());
            let s = surface(&ctx, &mol, &basis, &model, family);
            let result = s.optimize(&ctx, &mol, Settings::default(), &[held]);
            if stop.is_some() {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                let got = result.unwrap();
                assert_eq!(ctx.memory().used(), RETAINED);
                super::super::verify_final(&got.optimization, &got.final_state).unwrap();
                drop(got);
            }
            assert_eq!(ctx.memory().used(), 0);
            let samples = sink.samples.lock().unwrap();
            assert!(
                samples
                    .iter()
                    .any(|(scope, _)| scope.contains("model/optimize"))
            );
            let final_count = samples.iter().filter(|(scope, _)| scope == "root").count();
            assert_eq!(
                final_count,
                match stop {
                    None => 6,
                    Some(false) => 0,
                    Some(true) => 4,
                }
            );
            for (_, memory) in samples.iter() {
                assert_eq!(
                    *memory,
                    RETAINED + SURFACE_WORKSPACE_BYTES + super::super::OPTIMIZER_WORKSPACE_BYTES
                );
            }
        }
    }
}
