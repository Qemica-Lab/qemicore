//! Native X2C nuclear relaxation: independent reconstruction and resource guards.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::x2c::{
    GaussianNuclei, NuclearModel, Settings, gradient,
    response::{
        DIRECTION_BYTES,
        unrestricted::{Reference, Response},
    },
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

fn system(water: bool) -> (Molecule, BasisSet) {
    let atoms = if water {
        vec![
            ("O", [0.1, -0.2, 0.3]),
            ("H", [1.5, -0.1, 1.4]),
            ("H", [-1.3, 0.2, 1.4]),
        ]
    } else {
        vec![("He", [0.; 3]), ("H", [0.3, -0.2, 1.7])]
    };
    let mol = Molecule::new(
        atoms
            .into_iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        if water { 1 } else { 2 },
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}
fn settings(direct: bool) -> Settings {
    Settings {
        convergence: 1e-12,
        max_iterations: 256,
        direct,
        ..Settings::default()
    }
}
fn model(mol: &Molecule, gaussian: bool) -> NuclearModel {
    if gaussian {
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&vec![Length::bohr(0.1); mol.len()]).unwrap(),
        )
    } else {
        NuclearModel::Point
    }
}
fn displaced(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], step: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, d) in mol.atoms.iter_mut().zip(d) {
        a.position = Point::bohr(
            a.position.x + step * d[0],
            a.position.y + step * d[1],
            a.position.z + step * d[2],
        );
    }
    let mut basis = basis.clone();
    for s in &mut basis.shells {
        s.center = mol.atoms[s.atom].position;
    }
    (mol, basis)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    let diff = a.axpy(-1., b).unwrap().max_abs();
    assert!(
        diff < tolerance,
        "matrix defect {diff:e}, limit {tolerance:e}"
    );
}
fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut sum = 0.;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            sum += a.get(i, j) * b.get(j, i);
        }
    }
    sum
}
fn identities(reference: &Reference<'_>, r: &Response<'_>) {
    let state = reference.state();
    for (spin, channel) in [state.alpha(), state.beta()].into_iter().enumerate() {
        assert!(
            (trace(&r.relaxed.spin[spin].density, &state.hamiltonian.overlap)
                + trace(&channel.density, &r.explicit.overlap_derivative))
            .abs()
                < 1e-8
        );
        let c = &channel.coefficients;
        let dc = &r.relaxed.spin[spin].coefficients;
        let s = &state.hamiltonian.overlap;
        let metric = dc
            .transpose()
            .matmul(s)
            .unwrap()
            .matmul(c)
            .unwrap()
            .axpy(1., &c.transpose().matmul(s).unwrap().matmul(dc).unwrap())
            .unwrap()
            .axpy(
                1.,
                &c.transpose()
                    .matmul(&r.explicit.overlap_derivative)
                    .unwrap()
                    .matmul(c)
                    .unwrap(),
            )
            .unwrap();
        assert!(metric.max_abs() < 1e-8);
        for a in channel.n_occupied..c.rows() {
            for i in 0..channel.n_occupied {
                assert!(r.relaxed.spin[spin].mo_fock.get(a, i).abs() < 1e-8);
            }
        }
    }
    assert!(r.metric_residual < 1e-8);
}
fn bits(r: &Response<'_>) -> Vec<u64> {
    [
        &r.explicit.overlap,
        &r.explicit.overlap_derivative,
        &r.explicit.core,
        &r.explicit.core_derivative,
        &r.explicit.fock[0],
        &r.explicit.fock[1],
        &r.explicit.fock_derivative[0],
        &r.explicit.fock_derivative[1],
    ]
    .into_iter()
    .chain(
        r.relaxed
            .spin
            .iter()
            .flat_map(|s| [&s.coefficients, &s.density, &s.fock, &s.mo_fock]),
    )
    .flat_map(|m| m.as_slice().iter().copied())
    .chain([
        r.energy_derivative,
        r.metric_residual,
        r.explicit.nuclear.value,
        r.explicit.nuclear.derivative,
        r.relaxed.residual,
    ])
    .map(f64::to_bits)
    .chain([r.relaxed.iterations as u64])
    .collect()
}

#[test]
fn point_gaussian_dense_direct_match_two_step_reconvergence() {
    let ctx = Ctx::new();
    let (mol, basis) = system(true);
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]];
    for gaussian in [false, true] {
        let nuclei = model(&mol, gaussian);
        let mut results = Vec::new();
        for direct in [false, true] {
            let reference = Reference::new(&ctx, &mol, &basis, settings(direct), &nuclei).unwrap();
            let r = reference.directional(&ctx, &d).unwrap();
            identities(&reference, &r);
            let g = gradient::uhf(&ctx, &mol, &basis, reference.state()).unwrap();
            let projected: f64 = g
                .components
                .iter()
                .flatten()
                .zip(d.iter().flatten())
                .map(|(g, d)| g * d)
                .sum();
            assert!((r.energy_derivative - projected).abs() < 1e-8);
            for step in [1e-3, 5e-4] {
                let (mp, bp) = displaced(&mol, &basis, &d, step);
                let (mm, bm) = displaced(&mol, &basis, &d, -step);
                let p = Reference::new(&ctx, &mp, &bp, settings(direct), &nuclei).unwrap();
                let m = Reference::new(&ctx, &mm, &bm, settings(direct), &nuclei).unwrap();
                for (analytic, plus, minus) in [
                    (
                        &r.relaxed.spin[0].density,
                        &p.state().alpha().density,
                        &m.state().alpha().density,
                    ),
                    (
                        &r.relaxed.spin[1].density,
                        &p.state().beta().density,
                        &m.state().beta().density,
                    ),
                    (&r.relaxed.spin[0].fock, &p.fock()[0], &m.fock()[0]),
                    (&r.relaxed.spin[1].fock, &p.fock()[1], &m.fock()[1]),
                ] {
                    let difference = plus.axpy(-1., minus).unwrap();
                    let finite = Matrix::zeros(difference.rows(), difference.cols())
                        .axpy(0.5 / step, &difference)
                        .unwrap();
                    near(analytic, &finite, 5e-6);
                }
                let finite = (p.state().energy_total() - m.state().energy_total()) / (2. * step);
                assert!(
                    (finite - r.energy_derivative).abs() < 5e-6,
                    "energy {finite} vs {}",
                    r.energy_derivative
                );
            }
            results.push(r);
        }
        near(
            &results[0].relaxed.spin[0].density,
            &results[1].relaxed.spin[0].density,
            1e-8,
        );
        near(
            &results[0].relaxed.spin[0].fock,
            &results[1].relaxed.spin[0].fock,
            1e-8,
        );
        near(
            &results[0].relaxed.spin[1].density,
            &results[1].relaxed.spin[1].density,
            1e-8,
        );
        near(
            &results[0].relaxed.spin[1].fock,
            &results[1].relaxed.spin[1].fock,
            1e-8,
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn translation_scaling_reuse_owned_results_and_worker_bits() {
    let (mol, basis) = system(true);
    for gaussian in [false, true] {
        let run = |workers| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let nuclei = model(&mol, gaussian);
                    let reference =
                        Reference::new(&ctx, &mol, &basis, settings(false), &nuclei).unwrap();
                    let d = [[0., 0., 0.], [0.3, -0.2, 0.4], [-0.1, 0.2, 0.3]];
                    let r = reference.directional(&ctx, &d).unwrap();
                    identities(&reference, &r);
                    let translation = reference.directional(&ctx, &[[0.3, -0.2, 0.4]; 3]).unwrap();
                    assert!(
                        translation.relaxed.spin[0]
                            .density
                            .max_abs()
                            .max(translation.relaxed.spin[1].density.max_abs())
                            < 1e-8
                    );
                    assert!(
                        translation.relaxed.spin[0]
                            .fock
                            .max_abs()
                            .max(translation.relaxed.spin[1].fock.max_abs())
                            < 1e-8
                    );
                    assert!(translation.energy_derivative.abs() < 1e-8);
                    let scaled = reference
                        .directional(&ctx, &d.map(|p| p.map(|x| -2. * x)))
                        .unwrap();
                    near(
                        &scaled.relaxed.spin[0].density,
                        &Matrix::square(basis.n_functions())
                            .axpy(-2., &r.relaxed.spin[0].density)
                            .unwrap(),
                        1e-8,
                    );
                    assert!((scaled.energy_derivative + 2. * r.energy_derivative).abs() < 1e-8);
                    assert_eq!(bits(&r), bits(&reference.directional(&ctx, &d).unwrap()));
                    drop(scaled);
                    drop(translation);
                    drop(reference);
                    assert_eq!(ctx.memory().used(), 3 << 20);
                    let result = bits(&r);
                    drop(r);
                    assert_eq!(ctx.memory().used(), 0);
                    result
                })
        };
        let one = run(1);
        assert_eq!(one, run(2));
        assert_eq!(one, run(8));
    }
}

#[test]
fn cartesian_and_pure_d_shell_response_matches_reconvergence() {
    let ctx = Ctx::new();
    let (mol, _) = system(false);
    let d = [[0.1, -0.2, 0.3], [-0.2, 0.3, 0.1]];
    for pure in [false, true] {
        let shells = [(0, 0, 1.3), (0, 1, 0.7), (2, 0, 0.8)]
            .map(|(l, atom, exponent)| {
                let mut s = qemicore_basis::Shell::new(
                    l,
                    vec![exponent],
                    &[1.],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                s.pure = pure;
                s
            })
            .to_vec();
        let basis = BasisSet {
            name: "native X2C d-shell response".into(),
            shells,
        };
        for gaussian in [false, true] {
            let nuclei = model(&mol, gaussian);
            let reference = Reference::new(&ctx, &mol, &basis, settings(false), &nuclei).unwrap();
            let r = reference.directional(&ctx, &d).unwrap();
            identities(&reference, &r);
            for step in [1e-3, 5e-4] {
                let (mp, bp) = displaced(&mol, &basis, &d, step);
                let (mm, bm) = displaced(&mol, &basis, &d, -step);
                let p = Reference::new(&ctx, &mp, &bp, settings(false), &nuclei).unwrap();
                let m = Reference::new(&ctx, &mm, &bm, settings(false), &nuclei).unwrap();
                for (analytic, plus, minus) in [
                    (
                        &r.relaxed.spin[0].density,
                        &p.state().alpha().density,
                        &m.state().alpha().density,
                    ),
                    (
                        &r.relaxed.spin[1].density,
                        &p.state().beta().density,
                        &m.state().beta().density,
                    ),
                    (&r.relaxed.spin[0].fock, &p.fock()[0], &m.fock()[0]),
                    (&r.relaxed.spin[1].fock, &p.fock()[1], &m.fock()[1]),
                ] {
                    let difference = plus.axpy(-1., minus).unwrap();
                    near(
                        analytic,
                        &Matrix::square(difference.rows())
                            .axpy(0.5 / step, &difference)
                            .unwrap(),
                        5e-6,
                    );
                }
                let finite = (p.state().energy_total() - m.state().energy_total()) / (2. * step);
                assert!((finite - r.energy_derivative).abs() < 5e-6);
            }
        }
    }
}

#[test]
fn admission_bad_seeds_and_construction_failures_release_storage() {
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let r = Reference::new(&ctx, &mol, &basis, settings(false), &NuclearModel::Point).unwrap();
    let d = [[0.; 3], [0., 0., 1.]];
    let exact = Ctx::new().with_memory_limit(DIRECTION_BYTES);
    let response = r.directional(&exact, &d).unwrap();
    assert_eq!(exact.memory().used(), 3 << 20);
    drop(response);
    let short = Ctx::new().with_memory_limit(DIRECTION_BYTES - 1);
    assert_eq!(
        r.directional(&short, &d).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(
        r.directional(&exact, &d).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    for seed in [
        vec![],
        vec![[f64::NAN; 3]; 2],
        vec![[f64::INFINITY; 3]; 2],
        vec![[f64::MAX; 3]; 2],
    ] {
        assert!(r.directional(&exact, &seed).is_err());
        assert_eq!(exact.memory().used(), 0);
    }
    exact.cancel_token().cancel();
    assert_eq!(r.directional(&exact, &d).unwrap_err().code(), "CANCELLED");
    let zero = Ctx::new().with_memory_limit(0);
    assert_eq!(
        Reference::new(&zero, &mol, &basis, settings(false), &NuclearModel::Point)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(zero.memory().used(), 0);
    let bad = Settings {
        convergence: f64::NAN,
        ..settings(false)
    };
    let clean = Ctx::new();
    assert!(Reference::new(&clean, &mol, &basis, bad, &NuclearModel::Point).is_err());
    assert_eq!(clean.memory().used(), 0);
    let one_cycle = Settings {
        max_iterations: 1,
        ..settings(false)
    };
    assert!(Reference::new(&clean, &mol, &basis, one_cycle, &NuclearModel::Point).is_err());
    assert_eq!(clean.memory().used(), 0);
}

#[test]
fn coincident_finite_nuclei_and_fully_occupied_space() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(); 2],
        0,
        1,
    )
    .unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    basis.shells.truncate(1);
    let reference =
        Reference::new(&ctx, &mol, &basis, settings(false), &model(&mol, true)).unwrap();
    let response = reference
        .directional(&ctx, &[[0.; 3], [0., 0., 1.]])
        .unwrap();
    identities(&reference, &response);
    assert!(response.energy_derivative.abs() < 1e-8);
    assert_eq!(response.relaxed.iterations, 0);
    assert!(Reference::new(&ctx, &mol, &basis, settings(false), &NuclearModel::Point).is_err());
}

#[test]
fn live_cancellation_and_no_scf_during_response() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Sink {
        cancel: Option<Ctx>,
        leaving: bool,
        events: Mutex<Vec<String>>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            self.events.lock().unwrap().push(format!("{p:?}"));
            let edge = if self.leaving {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if edge
                && p.stage.ends_with("x2c/uhf-response")
                && let Some(ctx) = &self.cancel
            {
                ctx.cancel_token().cancel();
            }
        }
    }
    let source = Ctx::new();
    let (mol, basis) = system(false);
    let r = Reference::new(&source, &mol, &basis, settings(false), &NuclearModel::Point).unwrap();
    for cancel in [false, true] {
        for leaving in [false, true] {
            let base = Ctx::new();
            let sink = Arc::new(Sink {
                cancel: cancel.then(|| base.clone()),
                leaving,
                events: Mutex::new(Vec::new()),
            });
            let ctx = base.with_progress(sink.clone());
            let result = r.directional(&ctx, &[[0.; 3], [0., 0., 1.]]);
            if cancel {
                assert_eq!(result.unwrap_err().code(), "CANCELLED");
            } else {
                drop(result.unwrap());
            }
            assert_eq!(ctx.memory().used(), 0);
            assert!(
                !sink
                    .events
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|e| e.contains("ScfIteration"))
            );
        }
    }
}
