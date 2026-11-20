//! Native X2C nuclear relaxation: independent reconstruction and resource guards.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rohf::Convention;
use qemicore_scf::x2c::{
    GaussianNuclei, NuclearModel, Settings, gradient,
    response::{
        DIRECTION_BYTES,
        restricted_open::{Reference, Response},
    },
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

fn system(polyatomic: bool) -> (Molecule, BasisSet) {
    let atoms = if polyatomic {
        vec![
            ("C", [0.1, -0.2, 0.3]),
            ("H", [1.5, -0.1, 1.4]),
            ("H", [-1.3, 0.2, 1.4]),
            ("H", [0.2, 1.7, -0.8]),
        ]
    } else {
        vec![("He", [0.; 3]), ("H", [0.3, -0.2, 1.7])]
    };
    let mol = Molecule::new(
        atoms
            .into_iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        if polyatomic { 0 } else { 2 },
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
    for (spin, density) in [state.density_alpha(), state.density_beta()]
        .into_iter()
        .enumerate()
    {
        assert!(
            (trace(&r.relaxed.density[spin], &state.hamiltonian.overlap)
                + trace(density, &r.explicit.overlap_derivative))
            .abs()
                < 1e-8
        );
    }
    let c = state.coefficients();
    let dc = &r.relaxed.coefficients;
    let metric = dc
        .transpose()
        .matmul(&state.hamiltonian.overlap)
        .unwrap()
        .matmul(c)
        .unwrap()
        .axpy(
            1.,
            &c.transpose()
                .matmul(&state.hamiltonian.overlap)
                .unwrap()
                .matmul(dc)
                .unwrap(),
        )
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
    let occ = state.occupation();
    for a in occ.beta..occ.alpha {
        for i in 0..occ.beta {
            assert!(r.relaxed.mo_fock[1].get(a, i).abs() < 1e-8);
        }
    }
    for a in occ.alpha..c.rows() {
        for i in 0..occ.beta {
            assert!((r.relaxed.mo_fock[0].get(a, i) + r.relaxed.mo_fock[1].get(a, i)).abs() < 1e-8);
        }
        for i in occ.beta..occ.alpha {
            assert!(r.relaxed.mo_fock[0].get(a, i).abs() < 1e-8);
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
        &r.relaxed.coefficients,
        &r.relaxed.density[0],
        &r.relaxed.density[1],
        &r.relaxed.fock[0],
        &r.relaxed.fock[1],
        &r.relaxed.mo_fock[0],
        &r.relaxed.mo_fock[1],
    ]
    .into_iter()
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
fn physical_cross_multiplier_preserves_shared_not_independent_spin_stationarity() {
    let ctx = Ctx::new();
    let (mol, basis) = system(true);
    for gaussian in [false, true] {
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let r = Reference::new(
                &ctx,
                &mol,
                &basis,
                settings(false),
                convention,
                &model(&mol, gaussian),
            )
            .unwrap();
            let state = r.state();
            let c = state.coefficients();
            let ct = c.transpose();
            let occ = state.occupation();
            let fmo = r
                .fock()
                .each_ref()
                .map(|f| ct.matmul(f).unwrap().matmul(c).unwrap());
            let mut m = Matrix::square(c.cols());
            let mut wrong_effective = Matrix::square(c.cols());
            let mut cross = 0.0_f64;
            for i in 0..c.cols() {
                let count = usize::from(i < occ.alpha) + usize::from(i < occ.beta);
                wrong_effective.set(i, i, count as f64 * state.effective_orbital_energies()[i]);
                for j in 0..c.cols() {
                    let occupied_column = |row, col| {
                        (if col < occ.alpha {
                            fmo[0].get(row, col)
                        } else {
                            0.
                        }) + if col < occ.beta {
                            fmo[1].get(row, col)
                        } else {
                            0.
                        }
                    };
                    let value = 0.5 * (occupied_column(i, j) + occupied_column(j, i));
                    m.set(i, j, value);
                    if i < occ.beta && (occ.beta..occ.alpha).contains(&j) {
                        cross = cross.max(value.abs());
                    }
                }
            }
            assert!(
                cross > 1e-5,
                "fixture must exercise physical closed/open terms: {cross:e}"
            );
            near(
                r.weighted_density(),
                &c.matmul(&m).unwrap().matmul(&ct).unwrap(),
                1e-10,
            );
            let a = state.density_alpha();
            let b = state.density_beta();
            let projected = a
                .matmul(&r.fock()[0])
                .unwrap()
                .matmul(a)
                .unwrap()
                .axpy(1., &b.matmul(&r.fock()[1]).unwrap().matmul(b).unwrap())
                .unwrap();
            // Shared stationarity also makes sum_s P_s F_s P_s equal W.
            // It does not require either spin's independent UHF stationarity.
            near(r.weighted_density(), &projected, 1e-10);
            let mut spin_residual = 0.0_f64;
            for (spin, occupied) in [occ.alpha, occ.beta].into_iter().enumerate() {
                for v in occupied..c.cols() {
                    for o in 0..occupied {
                        spin_residual = spin_residual.max(fmo[spin].get(v, o).abs());
                    }
                }
            }
            assert!(
                spin_residual > 1e-5,
                "fixture must not be independently UHF stationary: {spin_residual:e}"
            );
            let wrong_effective = c.matmul(&wrong_effective).unwrap().matmul(&ct).unwrap();
            assert!(
                r.weighted_density()
                    .axpy(-1., &wrong_effective)
                    .unwrap()
                    .max_abs()
                    > 1e-5
            );
        }
    }
}

#[test]
fn point_gaussian_dense_direct_match_two_step_reconvergence() {
    let ctx = Ctx::new();
    let (mol, basis) = system(true);
    let d = [
        [0.1, -0.2, 0.3],
        [-0.3, 0.2, 0.1],
        [0.2, 0.1, -0.2],
        [0.1, -0.2, -0.1],
    ];
    for gaussian in [false, true] {
        let nuclei = model(&mol, gaussian);
        let mut results = Vec::new();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            for direct in [false, true] {
                let reference =
                    Reference::new(&ctx, &mol, &basis, settings(direct), convention, &nuclei)
                        .unwrap();
                let r = reference.directional(&ctx, &d).unwrap();
                identities(&reference, &r);
                let g = gradient::rohf(&ctx, &mol, &basis, reference.state()).unwrap();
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
                    let p = Reference::new(&ctx, &mp, &bp, settings(direct), convention, &nuclei)
                        .unwrap();
                    let m = Reference::new(&ctx, &mm, &bm, settings(direct), convention, &nuclei)
                        .unwrap();
                    for (analytic, plus, minus) in [
                        (
                            &r.relaxed.density[0],
                            p.state().density_alpha(),
                            m.state().density_alpha(),
                        ),
                        (
                            &r.relaxed.density[1],
                            p.state().density_beta(),
                            m.state().density_beta(),
                        ),
                        (&r.relaxed.fock[0], &p.fock()[0], &m.fock()[0]),
                        (&r.relaxed.fock[1], &p.fock()[1], &m.fock()[1]),
                    ] {
                        let difference = plus.axpy(-1., minus).unwrap();
                        let finite = Matrix::zeros(difference.rows(), difference.cols())
                            .axpy(0.5 / step, &difference)
                            .unwrap();
                        near(analytic, &finite, 5e-6);
                    }
                    let finite =
                        (p.state().energy_total() - m.state().energy_total()) / (2. * step);
                    assert!(
                        (finite - r.energy_derivative).abs() < 5e-6,
                        "energy {finite} vs {}",
                        r.energy_derivative
                    );
                }
                results.push(r);
            }
        }
        near(
            &results[0].relaxed.density[0],
            &results[1].relaxed.density[0],
            1e-8,
        );
        near(
            &results[0].relaxed.fock[0],
            &results[1].relaxed.fock[0],
            1e-8,
        );
        near(
            &results[0].relaxed.density[1],
            &results[1].relaxed.density[1],
            1e-8,
        );
        near(
            &results[0].relaxed.fock[1],
            &results[1].relaxed.fock[1],
            1e-8,
        );
        for r in results.iter().skip(1) {
            for spin in 0..2 {
                near(
                    &r.relaxed.density[spin],
                    &results[0].relaxed.density[spin],
                    2e-8,
                );
                near(&r.relaxed.fock[spin], &results[0].relaxed.fock[spin], 2e-8);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn translation_scaling_reuse_owned_results_and_worker_bits() {
    for convention in [Convention::Roothaan, Convention::Davidson] {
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
                        let reference = Reference::new(
                            &ctx,
                            &mol,
                            &basis,
                            settings(false),
                            convention,
                            &nuclei,
                        )
                        .unwrap();
                        let d = [
                            [0., 0., 0.],
                            [0.3, -0.2, 0.4],
                            [-0.1, 0.2, 0.3],
                            [0.1, -0.2, 0.1],
                        ];
                        let r = reference.directional(&ctx, &d).unwrap();
                        identities(&reference, &r);
                        let translation =
                            reference.directional(&ctx, &[[0.3, -0.2, 0.4]; 4]).unwrap();
                        assert!(
                            translation.relaxed.density[0]
                                .max_abs()
                                .max(translation.relaxed.density[1].max_abs())
                                < 1e-8
                        );
                        assert!(
                            translation.relaxed.fock[0]
                                .max_abs()
                                .max(translation.relaxed.fock[1].max_abs())
                                < 1e-8
                        );
                        assert!(translation.energy_derivative.abs() < 1e-8);
                        let scaled = reference
                            .directional(&ctx, &d.map(|p| p.map(|x| -2. * x)))
                            .unwrap();
                        near(
                            &scaled.relaxed.density[0],
                            &Matrix::square(basis.n_functions())
                                .axpy(-2., &r.relaxed.density[0])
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
}

#[test]
fn cartesian_and_pure_d_shell_response_matches_reconvergence() {
    for convention in [Convention::Roothaan, Convention::Davidson] {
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
                let reference =
                    Reference::new(&ctx, &mol, &basis, settings(false), convention, &nuclei)
                        .unwrap();
                let r = reference.directional(&ctx, &d).unwrap();
                identities(&reference, &r);
                for step in [1e-3, 5e-4] {
                    let (mp, bp) = displaced(&mol, &basis, &d, step);
                    let (mm, bm) = displaced(&mol, &basis, &d, -step);
                    let p = Reference::new(&ctx, &mp, &bp, settings(false), convention, &nuclei)
                        .unwrap();
                    let m = Reference::new(&ctx, &mm, &bm, settings(false), convention, &nuclei)
                        .unwrap();
                    for (analytic, plus, minus) in [
                        (
                            &r.relaxed.density[0],
                            p.state().density_alpha(),
                            m.state().density_alpha(),
                        ),
                        (
                            &r.relaxed.density[1],
                            p.state().density_beta(),
                            m.state().density_beta(),
                        ),
                        (&r.relaxed.fock[0], &p.fock()[0], &m.fock()[0]),
                        (&r.relaxed.fock[1], &p.fock()[1], &m.fock()[1]),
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
                    let finite =
                        (p.state().energy_total() - m.state().energy_total()) / (2. * step);
                    assert!((finite - r.energy_derivative).abs() < 5e-6);
                }
            }
        }
    }
}

#[test]
fn admission_bad_seeds_and_construction_failures_release_storage() {
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let r = Reference::new(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Convention::Roothaan,
        &NuclearModel::Point,
    )
    .unwrap();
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
        Reference::new(
            &zero,
            &mol,
            &basis,
            settings(false),
            Convention::Roothaan,
            &NuclearModel::Point
        )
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
    assert!(
        Reference::new(
            &clean,
            &mol,
            &basis,
            bad,
            Convention::Roothaan,
            &NuclearModel::Point
        )
        .is_err()
    );
    assert_eq!(clean.memory().used(), 0);
    let one_cycle = Settings {
        max_iterations: 1,
        ..settings(false)
    };
    assert!(
        Reference::new(
            &clean,
            &mol,
            &basis,
            one_cycle,
            Convention::Roothaan,
            &NuclearModel::Point
        )
        .is_err()
    );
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
    let reference = Reference::new(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Convention::Roothaan,
        &model(&mol, true),
    )
    .unwrap();
    let response = reference
        .directional(&ctx, &[[0.; 3], [0., 0., 1.]])
        .unwrap();
    identities(&reference, &response);
    assert!(response.energy_derivative.abs() < 1e-8);
    assert_eq!(response.relaxed.iterations, 0);
    assert!(
        Reference::new(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Convention::Roothaan,
            &NuclearModel::Point
        )
        .is_err()
    );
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
                && p.stage.ends_with("x2c/rohf-response")
                && let Some(ctx) = &self.cancel
            {
                ctx.cancel_token().cancel();
            }
        }
    }
    let source = Ctx::new();
    let (mol, basis) = system(false);
    let r = Reference::new(
        &source,
        &mol,
        &basis,
        settings(false),
        Convention::Roothaan,
        &NuclearModel::Point,
    )
    .unwrap();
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
