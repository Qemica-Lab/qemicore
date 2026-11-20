use super::*;
use crate::functional::{
    b3lyp::B3lyp,
    lda::Svwn,
    pbe::{Pbe, Pbe0},
};
use qemicore_common::{
    ctx::{Detail, Progress, ProgressSink},
    units::Length,
};
use qemicore_mol::{Atom, Point};
use std::sync::{Arc, Mutex};

fn system(spin: Spin) -> (Molecule, BasisSet) {
    let (atoms, mult) = if spin == Spin::Restricted {
        (
            vec![
                ("O", [0.1, -0.2, 0.3]),
                ("H", [1.5, -0.2, 1.4]),
                ("H", [-1.3, -0.2, 1.4]),
            ],
            1,
        )
    } else {
        (vec![("C", [0.; 3]), ("H", [0., 0., 2.1])], 2)
    };
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        mult,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
fn functional(which: usize) -> Box<dyn Functional> {
    match which {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        _ => Box::new(B3lyp),
    }
}
fn settings(direct: bool) -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}
fn grid() -> GridSettings {
    GridSettings {
        radial: 25,
        angular_degree: 11,
        prune: false,
    }
}
fn nuclei(mol: &Molecule, finite: bool) -> NuclearModel {
    if finite {
        NuclearModel::Gaussian(
            crate::x2c::GaussianNuclei::from_rms_radii(&vec![Length::bohr(0.1); mol.len()])
                .unwrap(),
        )
    } else {
        NuclearModel::Point
    }
}

#[test]
fn lda_gga_hybrid_both_spins_and_nuclei_match_independent_two_step_energies() {
    for spin in [Spin::Restricted, Spin::Unrestricted] {
        let (mol, basis) = system(spin);
        for finite in [false, true] {
            let nuclei = nuclei(&mol, finite);
            for which in 0..4 {
                let ctx = Ctx::new();
                let got = run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    spin,
                    functional(which),
                    grid(),
                    &nuclei,
                )
                .unwrap();
                let old = crate::x2c::run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    spin,
                    functional(which),
                    grid(),
                    &nuclei,
                )
                .unwrap();
                assert_eq!(
                    got.reference.state.energy_total().to_bits(),
                    old.state.energy_total().to_bits()
                );
                assert_eq!(got.reference.xc_energy.to_bits(), old.xc_energy.to_bits());
                assert!(got.gradient.energy_consistency < 1e-8);
                assert!(got.gradient.metric_residual < 1e-8);
                for axis in 0..3 {
                    let net: f64 = got.gradient.components.iter().map(|g| g[axis]).sum();
                    assert!(net.abs() < 1e-8, "translation {spin:?} {which} {net}");
                }
                for step in [1e-3, 5e-4] {
                    let energy = |sign| {
                        let mut m = mol.clone();
                        m.atoms[1].position.z += sign * step;
                        let b = BasisSet::build("STO-3G", &m).unwrap();
                        crate::x2c::run_with_nuclei(
                            &ctx,
                            &m,
                            &b,
                            settings(false),
                            spin,
                            functional(which),
                            grid(),
                            &nuclei,
                        )
                        .unwrap()
                        .state
                        .energy_total()
                    };
                    let numerical = (energy(1.) - energy(-1.)) / (2. * step);
                    assert!(
                        (numerical - got.gradient.components[1][2]).abs() < 5e-6,
                        "{spin:?} functional={which} finite={finite} step={step}: analytic={} numerical={numerical}",
                        got.gradient.components[1][2]
                    );
                }
                let direct = run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings(true),
                    spin,
                    functional(which),
                    grid(),
                    &nuclei,
                )
                .unwrap();
                for (a, b) in got
                    .gradient
                    .components
                    .iter()
                    .flatten()
                    .zip(direct.gradient.components.iter().flatten())
                {
                    assert!((a - b).abs() < 1e-8);
                }
                drop((got, old, direct));
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}

#[test]
fn closed_shell_spin_reduction_and_thread_bits_include_xc_grid_response() {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0.2, 0.3, 1.6)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for finite in [false, true] {
        let model = nuclei(&mol, finite);
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let r = run_with_nuclei(
                        &ctx,
                        &mol,
                        &basis,
                        settings(false),
                        Spin::Restricted,
                        functional(3),
                        grid(),
                        &model,
                    )
                    .unwrap();
                    let u = run_with_nuclei(
                        &ctx,
                        &mol,
                        &basis,
                        settings(false),
                        Spin::Unrestricted,
                        functional(3),
                        grid(),
                        &model,
                    )
                    .unwrap();
                    for (a, b) in r
                        .gradient
                        .components
                        .iter()
                        .flatten()
                        .zip(u.gradient.components.iter().flatten())
                    {
                        assert!((a - b).abs() < 1e-8);
                    }
                    (r.gradient, u.gradient)
                })
        };
        let serial = evaluate(1);
        assert_eq!(serial, evaluate(2));
        assert_eq!(serial, evaluate(8));
    }
}

#[test]
fn gradient_admission_exact_short_live_and_precancel_release_storage() {
    let (mol, basis) = system(Spin::Unrestricted);
    let model = NuclearModel::Point;
    let plan = crate::x2c::work_plan_with_nuclei(
        &Ctx::new(),
        &mol,
        &basis,
        settings(false),
        Spin::Unrestricted,
        grid(),
        &model,
    )
    .unwrap();
    let bytes = plan.memory_bytes + additional_bytes(&plan);
    let evaluate = |ctx| {
        run_with_nuclei(
            ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Unrestricted,
            functional(2),
            grid(),
            &model,
        )
        .map(drop)
    };
    let exact = Ctx::new().with_memory_limit(bytes);
    evaluate(&exact).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(evaluate(&low).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(low.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(evaluate(&exact).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    exact.cancel_token().cancel();
    assert_eq!(evaluate(&exact).unwrap_err().code(), "CANCELLED");
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn one_scf_history_and_mid_gradient_cancellation_never_return_partial_state() {
    struct Sink {
        cancel: Option<Ctx>,
        events: Mutex<Vec<Detail>>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            self.events.lock().unwrap().push(p.detail.clone());
            if matches!(p.detail, Detail::GradientComponent { .. })
                && let Some(ctx) = &self.cancel
            {
                ctx.cancel_token().cancel();
            }
        }
    }
    let (mol, basis) = system(Spin::Restricted);
    for cancel in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            cancel: cancel.then(|| base.clone()),
            events: Mutex::new(Vec::new()),
        });
        let ctx = base.with_progress(sink.clone());
        let got = run_with_nuclei(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(1),
            grid(),
            &NuclearModel::Point,
        );
        let events = sink.events.lock().unwrap();
        if cancel {
            assert_eq!(got.unwrap_err().code(), "CANCELLED");
        } else {
            let got = got.unwrap();
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Detail::ScfIteration { .. }))
                    .count(),
                got.reference.state.iterations() as usize
            );
        }
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Detail::GradientComponent { .. }))
                .count(),
            if cancel { 1 } else { 3 * mol.len() }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_exchange_limit_and_supplied_contribution_guards_cover_empty_beta() {
    #[derive(Debug)]
    struct Zero;
    impl Functional for Zero {
        fn name(&self) -> &'static str {
            "zero-xc-gradient-test"
        }
        fn exact_exchange(&self) -> f64 {
            1.
        }
        fn evaluate(&self, _: &crate::functional::Density) -> crate::functional::Value {
            crate::functional::Value::default()
        }
    }
    for (charge, mult, spin) in [(1, 1, Spin::Restricted), (2, 2, Spin::Unrestricted)] {
        let mol = Molecule::new(
            vec![
                Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
                Atom::new("H", Point::bohr(0.2, 0.3, 1.6)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        for finite in [false, true] {
            let model = nuclei(&mol, finite);
            let got = run_with_nuclei(
                &ctx,
                &mol,
                &basis,
                settings(false),
                spin,
                Box::new(Zero),
                grid(),
                &model,
            )
            .unwrap();
            let hf =
                qemicore_scf::x2c::run_uhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model)
                    .unwrap();
            let expected = native::uhf(&ctx, &mol, &basis, &hf).unwrap();
            for (a, b) in got
                .gradient
                .components
                .iter()
                .flatten()
                .zip(expected.components.iter().flatten())
            {
                assert!((a - b).abs() < 1e-8);
            }
            let state = &got.reference.state;
            let different = BasisSet::build("6-31G", &mol).unwrap();
            let zero = [[0.; 3]; 2];
            let nan = [[f64::NAN; 3]; 2];
            for (basis, energy, gradient, code) in [
                (&basis, 0., &[][..], "INVALID_INPUT"),
                (&basis, f64::NAN, &zero[..], "INVALID_INPUT"),
                (&basis, 0., &nan[..], "INVALID_INPUT"),
                (&basis, 0.1, &zero[..], "NUMERIC"),
                (&different, 0., &zero[..], "INVALID_INPUT"),
            ] {
                assert_eq!(
                    native::contributed(
                        &ctx,
                        &mol,
                        basis,
                        state,
                        Contribution { energy, gradient }
                    )
                    .unwrap_err()
                    .code(),
                    code
                );
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn same_named_custom_functionals_keep_their_own_pruned_grid_response() {
    use crate::functional::mixture::Mixture;
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(0.8, 0.5, 1.7)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let grid = GridSettings {
        prune: true,
        ..grid()
    };
    let model = nuclei(&mol, true);
    let mut gradients = Vec::new();
    for exchange in [0.2, 0.6] {
        // Deliberately collide with a built-in name: response must use the
        // retained object, not reconstruct a functional from its label.
        let make = || -> Box<dyn Functional> {
            Box::new(
                Mixture::new(
                    "PBE0",
                    exchange,
                    &[(1. - exchange, "pbe-x"), (0.7, "pbe-c")],
                )
                .unwrap(),
            )
        };
        let got = run_with_nuclei(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            make(),
            grid,
            &model,
        )
        .unwrap();
        for axis in 0..3 {
            for step in [1e-3, 5e-4] {
                let energy = |sign| {
                    let mut moved = mol.clone();
                    let point = &mut moved.atoms[1].position;
                    match axis {
                        0 => point.x += sign * step,
                        1 => point.y += sign * step,
                        _ => point.z += sign * step,
                    }
                    let basis = BasisSet::build("STO-3G", &moved).unwrap();
                    crate::x2c::run_with_nuclei(
                        &ctx,
                        &moved,
                        &basis,
                        settings(false),
                        Spin::Restricted,
                        make(),
                        grid,
                        &model,
                    )
                    .unwrap()
                    .state
                    .energy_total()
                };
                let numerical = (energy(1.) - energy(-1.)) / (2. * step);
                assert!(
                    (got.gradient.components[1][axis] - numerical).abs() < 5e-6,
                    "exchange={exchange} axis={axis} step={step}: analytic={} numerical={numerical}",
                    got.gradient.components[1][axis]
                );
            }
        }
        gradients.push(got.gradient.components.clone());
    }
    assert!(
        gradients[0]
            .iter()
            .flatten()
            .zip(gradients[1].iter().flatten())
            .any(|(a, b)| (a - b).abs() > 1e-5)
    );
    assert_eq!(ctx.memory().used(), 0);
}
