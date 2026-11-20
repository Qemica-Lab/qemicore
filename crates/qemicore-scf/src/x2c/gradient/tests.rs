use super::*;
use crate::rohf::Convention;
use crate::x2c::{
    GaussianNuclei, NuclearModel, Settings, run_rhf_with_nuclei, run_rohf_with_nuclei,
    run_uhf_with_nuclei,
};
use qemicore_common::units::Length;
use qemicore_mol::{Atom, Point};

fn system(symbols: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        symbols
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

fn water() -> (Molecule, BasisSet) {
    system(
        &[
            ("O", [0.1, -0.2, 0.3]),
            ("H", [1.5, -0.2, 1.4]),
            ("H", [-1.3, -0.2, 1.4]),
        ],
        0,
        1,
    )
}

fn settings(direct: bool) -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}

fn models(mol: &Molecule) -> [NuclearModel; 2] {
    [
        NuclearModel::Point,
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&vec![Length::bohr(0.1); mol.len()]).unwrap(),
        ),
    ]
}

fn displaced(mol: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
    let mut m = mol.clone();
    let p = &mut m.atoms[atom].position;
    match axis {
        0 => p.x += step,
        1 => p.y += step,
        _ => p.z += step,
    }
    m
}

fn invariance(mol: &Molecule, g: &Gradient) {
    assert!(g.energy_consistency < 1e-8);
    assert!(g.metric_residual < 1e-8);
    let mut force = [0.; 3];
    let mut torque = [0.; 3];
    for (atom, grad) in mol.atoms.iter().zip(&g.components) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..3 {
            force[i] += grad[i];
            torque[i] += r[(i + 1) % 3] * grad[(i + 2) % 3] - r[(i + 2) % 3] * grad[(i + 1) % 3];
        }
    }
    for x in force.into_iter().chain(torque) {
        assert!(x.abs() < 1e-8, "invariance {x:e}");
    }
}

#[test]
fn rhf_point_and_gaussian_water_match_two_step_reconverged_energies() {
    let ctx = Ctx::new();
    let (mol, basis) = water();
    for model in models(&mol) {
        let state = run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
        let got = rhf(&ctx, &mol, &basis, &state).unwrap();
        invariance(&mol, &got);
        for (atom, axis) in [(0, 2), (1, 0), (1, 2)] {
            for step in [1e-3, 5e-4] {
                let energy = |sign| {
                    let m = displaced(&mol, atom, axis, sign * step);
                    let b = BasisSet::build("STO-3G", &m).unwrap();
                    run_rhf_with_nuclei(&ctx, &m, &b, settings(false), &model)
                        .unwrap()
                        .energy_total()
                };
                let finite = (energy(1.) - energy(-1.)) / (2. * step);
                assert!(
                    (got.components[atom][axis] - finite).abs() < 5e-6,
                    "{model:?} atom={atom} axis={axis} step={step}: analytic={} finite={finite}",
                    got.components[atom][axis]
                );
            }
        }
        let direct = run_rhf_with_nuclei(&ctx, &mol, &basis, settings(true), &model).unwrap();
        let dg = rhf(&ctx, &mol, &basis, &direct).unwrap();
        for (a, b) in got
            .components
            .iter()
            .flatten()
            .zip(dg.components.iter().flatten())
        {
            assert!((a - b).abs() < 1e-8);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn uhf_radical_and_zero_beta_match_two_step_reconverged_energies() {
    let ctx = Ctx::new();
    for (mol, basis) in [
        system(&[("C", [0.; 3]), ("H", [0., 0., 2.1])], 0, 2),
        system(&[("He", [0.; 3]), ("H", [0., 0., 1.7])], 2, 2),
    ] {
        for model in models(&mol) {
            let state = run_uhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
            let got = uhf(&ctx, &mol, &basis, &state).unwrap();
            invariance(&mol, &got);
            for step in [1e-3, 5e-4] {
                let energy = |sign| {
                    let m = displaced(&mol, 1, 2, sign * step);
                    let b = BasisSet::build("STO-3G", &m).unwrap();
                    run_uhf_with_nuclei(&ctx, &m, &b, settings(false), &model)
                        .unwrap()
                        .energy_total()
                };
                let finite = (energy(1.) - energy(-1.)) / (2. * step);
                assert!(
                    (got.components[1][2] - finite).abs() < 5e-6,
                    "{model:?} step={step}: analytic={} finite={finite}",
                    got.components[1][2]
                );
            }
            let direct = run_uhf_with_nuclei(&ctx, &mol, &basis, settings(true), &model).unwrap();
            let dg = uhf(&ctx, &mol, &basis, &direct).unwrap();
            for (a, b) in got
                .components
                .iter()
                .flatten()
                .zip(dg.components.iter().flatten())
            {
                assert!((a - b).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn closed_shell_uhf_reduces_to_rhf_and_threads_are_bitwise() {
    let (mol, basis) = system(&[("He", [0.; 3]), ("H", [0.2, 0.3, 1.6])], 1, 1);
    for model in models(&mol) {
        let evaluate = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let r =
                        run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
                    let u =
                        run_uhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
                    let rg = rhf(&ctx, &mol, &basis, &r).unwrap();
                    let ug = uhf(&ctx, &mol, &basis, &u).unwrap();
                    for (a, b) in rg
                        .components
                        .iter()
                        .flatten()
                        .zip(ug.components.iter().flatten())
                    {
                        assert!((a - b).abs() < 1e-8);
                    }
                    (rg, ug)
                })
        };
        assert_eq!(evaluate(1), evaluate(2));
        assert_eq!(evaluate(1), evaluate(8));
    }
}

#[test]
fn exact_admission_cancellation_and_mismatched_references_are_refused() {
    let (mol, basis) = system(&[("H", [0., 0., -0.7]), ("H", [0., 0., 0.7])], 0, 1);
    let ctx = Ctx::new();
    let mut state =
        run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &NuclearModel::Point).unwrap();
    let low = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        rhf(&low, &mol, &basis, &state).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    rhf(&exact, &mol, &basis, &state).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(
        rhf(&exact, &mol, &basis, &state).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    exact.cancel_token().cancel();
    assert_eq!(
        rhf(&exact, &mol, &basis, &state).unwrap_err().code(),
        "CANCELLED"
    );
    let moved = displaced(&mol, 1, 2, 0.01);
    assert_eq!(
        rhf(&ctx, &moved, &basis, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let other = BasisSet::build("6-31G", &mol).unwrap();
    assert_eq!(
        rhf(&ctx, &mol, &other, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let charged = Molecule::new(mol.atoms.clone(), 1, 2).unwrap();
    assert_eq!(
        rhf(&ctx, &charged, &basis, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    state.hamiltonian.hcore.set(0, 0, 123.);
    assert_eq!(
        rhf(&ctx, &mol, &basis, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    drop(state);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn progress_contains_no_extra_scf_and_mid_gradient_cancellation_releases_scratch() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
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
    let (mol, basis) = system(&[("H", [0., 0., -0.7]), ("H", [0., 0., 0.7])], 0, 1);
    let reference = Ctx::new();
    let state = run_rhf_with_nuclei(
        &reference,
        &mol,
        &basis,
        settings(false),
        &NuclearModel::Point,
    )
    .unwrap();
    let shared = run_rohf_with_nuclei(
        &reference,
        &mol,
        &basis,
        settings(false),
        Convention::Davidson,
        &NuclearModel::Point,
    )
    .unwrap();
    for shared_orbitals in [false, true] {
        for cancel in [false, true] {
            let base = Ctx::new();
            let sink = Arc::new(Sink {
                cancel: cancel.then(|| base.clone()),
                events: Mutex::new(Vec::new()),
            });
            let ctx = base.with_progress(sink.clone());
            let result = if shared_orbitals {
                rohf(&ctx, &mol, &basis, &shared)
            } else {
                rhf(&ctx, &mol, &basis, &state)
            };
            if cancel {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                result.unwrap();
            }
            assert_eq!(ctx.memory().used(), 0);
            let events = sink.events.lock().unwrap();
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, Detail::ScfIteration { .. }))
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Detail::GradientComponent { .. }))
                    .count(),
                if cancel { 1 } else { 6 }
            );
        }
    }
}

#[test]
fn coincident_gaussian_nuclei_have_finite_zero_gradient() {
    let (mol, mut basis) = system(&[("H", [0.; 3]), ("H", [0.; 3])], 0, 1);
    basis.shells.truncate(1);
    let ctx = Ctx::new();
    let model =
        NuclearModel::Gaussian(GaussianNuclei::from_rms_radii(&[Length::bohr(0.5); 2]).unwrap());
    let state = run_rhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model).unwrap();
    let got = rhf(&ctx, &mol, &basis, &state).unwrap();
    invariance(&mol, &got);
    for x in got.components.iter().flatten() {
        assert!(x.abs() < 1e-10);
    }
}

#[test]
fn rohf_shared_multiplier_keeps_cross_block_terms_and_metric_transport() {
    let mut a = Matrix::square(4);
    let mut b = Matrix::square(4);
    for i in 0..4 {
        a.set(i, i, i as f64 - 3.);
        b.set(i, i, 0.2 + 0.7 * (i as f64 - 3.));
    }
    for (i, j, fa, fb) in [(0, 1, 0.2, -0.1), (1, 2, 0.3, 0.), (0, 3, 0.1, -0.1)] {
        a.set(i, j, fa);
        a.set(j, i, fa);
        b.set(i, j, fb);
        b.set(j, i, fb);
    }
    let occ = qemicore_mol::Occupation { alpha: 3, beta: 2 };
    let c = Matrix::identity(4);
    let w = shared_multiplier(&a, &b, &c, occ).unwrap();
    assert!((w.get(1, 2) - 0.3).abs() < 1e-14);
    // A nonorthogonal coefficient deformation has S' = -(D+D^T).
    // Independently differentiate the frozen-spin one-body energy. The
    // opposing alpha/beta occupied-virtual terms must cancel only in the sum.
    let mut d = Matrix::square(4);
    for i in 0..4 {
        for j in 0..4 {
            d.set(i, j, 0.03 * (1 + i + 2 * j) as f64);
        }
    }
    let energy = |t| {
        let x = c.axpy(t, &d).unwrap();
        let mut e = 0.;
        for (f, count) in [(&a, occ.alpha), (&b, occ.beta)] {
            for orbital in 0..count {
                for i in 0..4 {
                    for j in 0..4 {
                        e += x.get(i, orbital) * f.get(i, j) * x.get(j, orbital);
                    }
                }
            }
        }
        e
    };
    let mut derivative = 0.;
    for i in 0..4 {
        for j in 0..4 {
            derivative += w.get(i, j) * (d.get(i, j) + d.get(j, i));
        }
    }
    assert!((derivative - (energy(1e-4) - energy(-1e-4)) / 2e-4).abs() < 1e-9);
    let mut rotated = c.clone();
    let (sin, cos) = 0.37_f64.sin_cos();
    rotated.set(0, 0, cos);
    rotated.set(1, 1, cos);
    rotated.set(1, 0, sin);
    rotated.set(0, 1, -sin);
    let other = shared_multiplier(&a, &b, &rotated, occ).unwrap();
    assert!(w.axpy(-1., &other).unwrap().norm() < 1e-12);
    b.set(1, 2, 0.1);
    b.set(2, 1, 0.1);
    assert_eq!(
        shared_multiplier(&a, &b, &c, occ).unwrap_err().code(),
        "NUMERIC"
    );
}

#[test]
fn rohf_both_conventions_and_nuclear_models_match_two_step_energies() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&[("C", [0.1, -0.2, 0.3]), ("H", [0.4, 0.2, 2.4])], 0, 2);
    for model in models(&mol) {
        let mut gradients = Vec::new();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            for direct in [false, true] {
                let state =
                    run_rohf_with_nuclei(&ctx, &mol, &basis, settings(direct), convention, &model)
                        .unwrap();
                let got = rohf(&ctx, &mol, &basis, &state).unwrap();
                invariance(&mol, &got);
                for axis in [0, 2] {
                    for step in [1e-3, 5e-4] {
                        let energy = |sign| {
                            let m = displaced(&mol, 1, axis, sign * step);
                            let b = BasisSet::build("STO-3G", &m).unwrap();
                            run_rohf_with_nuclei(&ctx, &m, &b, settings(direct), convention, &model)
                                .unwrap()
                                .energy_total()
                        };
                        let finite = (energy(1.) - energy(-1.)) / (2. * step);
                        assert!(
                            (got.components[1][axis] - finite).abs() < 5e-6,
                            "{convention:?} {model:?} direct={direct} axis={axis} step={step}: analytic={} finite={finite}",
                            got.components[1][axis]
                        );
                    }
                }
                gradients.push(got);
            }
        }
        for g in &gradients[1..] {
            for (a, b) in gradients[0]
                .components
                .iter()
                .flatten()
                .zip(g.components.iter().flatten())
            {
                assert!((a - b).abs() < 1e-8, "convention/build mismatch {a} {b}");
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rohf_closed_shell_zero_beta_reductions_and_threads_are_bitwise() {
    for (charge, mult) in [(1, 1), (2, 2)] {
        let (mol, basis) = system(&[("He", [0.; 3]), ("H", [0.2, 0.3, 1.6])], charge, mult);
        for model in models(&mol) {
            let evaluate = |threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let u = run_uhf_with_nuclei(&ctx, &mol, &basis, settings(false), &model)
                            .unwrap();
                        let expected = uhf(&ctx, &mol, &basis, &u).unwrap();
                        [Convention::Roothaan, Convention::Davidson].map(|convention| {
                            let state = run_rohf_with_nuclei(
                                &ctx,
                                &mol,
                                &basis,
                                settings(false),
                                convention,
                                &model,
                            )
                            .unwrap();
                            let got = rohf(&ctx, &mol, &basis, &state).unwrap();
                            for (a, b) in got
                                .components
                                .iter()
                                .flatten()
                                .zip(expected.components.iter().flatten())
                            {
                                assert!((a - b).abs() < 1e-8);
                            }
                            got
                        })
                    })
            };
            assert_eq!(evaluate(1), evaluate(2));
            assert_eq!(evaluate(1), evaluate(8));
        }
    }
}

#[test]
fn rohf_gradient_admission_and_reference_guards_release_memory() {
    let (mol, basis) = system(&[("Li", [0.; 3]), ("H", [0., 0., 2.8])], 1, 2);
    let reference = Ctx::new();
    let mut state = run_rohf_with_nuclei(
        &reference,
        &mol,
        &basis,
        settings(false),
        Convention::Roothaan,
        &NuclearModel::Point,
    )
    .unwrap();
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    rohf(&exact, &mol, &basis, &state).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        rohf(&low, &mol, &basis, &state).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(
        rohf(&exact, &mol, &basis, &state).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let moved = displaced(&mol, 1, 2, 0.01);
    assert_eq!(
        rohf(&exact, &moved, &basis, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let other = BasisSet::build("6-31G", &mol).unwrap();
    assert_eq!(
        rohf(&exact, &mol, &other, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let charged = Molecule::new(mol.atoms.clone(), 0, 1).unwrap();
    assert_eq!(
        rohf(&exact, &charged, &basis, &state).unwrap_err().code(),
        "INVALID_INPUT"
    );
    state.hamiltonian.hcore.set(0, 0, 123.);
    assert!(rohf(&exact, &mol, &basis, &state).is_err());
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        rohf(&exact, &mol, &basis, &state).unwrap_err().code(),
        "CANCELLED"
    );
    drop(state);
    assert_eq!(reference.memory().used(), 0);
}
