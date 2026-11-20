//! Relaxed native X2C Hessians against independent stationary gradients.
use qemicore_basis::BasisSet;
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rohf::Convention;
use qemicore_scf::x2c::{
    GaussianNuclei, NuclearModel, Settings, gradient,
    response::restricted_open::{
        Reference,
        hessian::{Hessian, OUTPUT_BYTES, PEAK_BYTES},
    },
};
use qemicore_tensor::workspace::Reservation;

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
fn displaced(mol: &Molecule, basis: &BasisSet, column: usize, step: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    let atom = &mut mol.atoms[column / 3];
    let mut p = [atom.position.x, atom.position.y, atom.position.z];
    p[column % 3] += step;
    atom.position = Point::bohr(p[0], p[1], p[2]);
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}
fn invariants(mol: &Molecule, h: &Hessian<'_>) {
    assert!(h.asymmetry < 2e-8, "asymmetry {}", h.asymmetry);
    assert!(
        h.translational_residual < 2e-8,
        "translation {}",
        h.translational_residual
    );
    assert!(h.energy_consistency < 1e-8);
    assert!(h.metric_residual < 1e-8);
    assert_eq!(h.matrix, h.matrix.transpose());
    // At a nonstationary geometry H*(Omega R) = Omega*g, not zero.
    for axis in 0..3 {
        let rotation: Vec<f64> = mol
            .atoms
            .iter()
            .flat_map(|a| {
                let p = [a.position.x, a.position.y, a.position.z];
                let mut d = [0.; 3];
                d[(axis + 1) % 3] = -p[(axis + 2) % 3];
                d[(axis + 2) % 3] = p[(axis + 1) % 3];
                d
            })
            .collect();
        for row in 0..rotation.len() {
            let value: f64 = rotation
                .iter()
                .enumerate()
                .map(|(col, x)| h.matrix.get(row, col) * x)
                .sum();
            let g = h.gradient[row / 3];
            let mut expected = [0.; 3];
            expected[(axis + 1) % 3] = -g[(axis + 2) % 3];
            expected[(axis + 2) % 3] = g[(axis + 1) % 3];
            assert!(
                (value - expected[row % 3]).abs() < 2e-8,
                "rotation axis {axis} row {row}: {value} vs {}",
                expected[row % 3]
            );
        }
    }
}
fn check_columns(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &NuclearModel,
    direct: bool,
    convention: Convention,
    h: &Hessian<'_>,
) {
    for col in 0..3 * mol.len() {
        for step in [2e-4, 1e-4] {
            let gradient = |sign| {
                let (m, b) = displaced(mol, basis, col, sign * step);
                let r = Reference::new(ctx, &m, &b, settings(direct), convention, nuclei).unwrap();
                gradient::rohf(ctx, &m, &b, r.state()).unwrap().components
            };
            let (p, m) = (gradient(1.), gradient(-1.));
            for row in 0..3 * mol.len() {
                let fd = (p[row / 3][row % 3] - m[row / 3][row % 3]) / (2. * step);
                let got = h.matrix.get(row, col);
                assert!(
                    (got - fd).abs() < 5e-6,
                    "({row},{col}) step {step}: {got} vs {fd}"
                );
            }
        }
    }
}
fn bits(h: &Hessian<'_>) -> Vec<u64> {
    h.matrix
        .as_slice()
        .iter()
        .copied()
        .chain(h.gradient.iter().flatten().copied())
        .chain(h.residuals.iter().copied())
        .chain([
            h.asymmetry,
            h.translational_residual,
            h.energy_consistency,
            h.metric_residual,
        ])
        .map(f64::to_bits)
        .chain(h.iterations.iter().map(|&n| n as u64))
        .collect()
}

#[test]
fn zero_beta_reduces_to_uhf_response_and_hessian() {
    use qemicore_scf::x2c::response::unrestricted::Reference as UhfReference;
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.1, 0.2]];
    for gaussian in [false, true] {
        for convention in [Convention::Roothaan, Convention::Davidson] {
            for direct in [false, true] {
                let nuclei = model(&mol, gaussian);
                let r = Reference::new(&ctx, &mol, &basis, settings(direct), convention, &nuclei)
                    .unwrap();
                let u = UhfReference::new(&ctx, &mol, &basis, settings(direct), &nuclei).unwrap();
                assert_eq!(r.state().occupation().beta, 0);
                let rr = r.directional(&ctx, &d).unwrap();
                let ur = u.directional(&ctx, &d).unwrap();
                for spin in 0..2 {
                    assert!(
                        rr.relaxed.density[spin]
                            .axpy(-1., &ur.relaxed.spin[spin].density)
                            .unwrap()
                            .max_abs()
                            < 2e-8
                    );
                    assert!(
                        rr.relaxed.fock[spin]
                            .axpy(-1., &ur.relaxed.spin[spin].fock)
                            .unwrap()
                            .max_abs()
                            < 2e-8
                    );
                }
                assert!((rr.energy_derivative - ur.energy_derivative).abs() < 2e-8);
                let rh = r.hessian(&ctx).unwrap();
                let uh = u.hessian(&ctx).unwrap();
                invariants(&mol, &rh);
                assert!(rh.matrix.axpy(-1., &uh.matrix).unwrap().max_abs() < 2e-8);
            }
        }
    }
}

#[test]
fn closed_shell_reduction_matches_rhf_response_and_hessian() {
    for convention in [Convention::Roothaan, Convention::Davidson] {
        use qemicore_scf::x2c::response::Reference as RhfReference;
        let ctx = Ctx::new();
        let (open, _) = system(false);
        let mol = Molecule::new(open.atoms, 1, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let d = [[0.1, -0.2, 0.3], [-0.3, 0.1, 0.2]];
        for gaussian in [false, true] {
            for direct in [false, true] {
                let nuclei = model(&mol, gaussian);
                let r = RhfReference::new(&ctx, &mol, &basis, settings(direct), &nuclei).unwrap();
                let u = Reference::new(&ctx, &mol, &basis, settings(direct), convention, &nuclei)
                    .unwrap();
                let rr = r.directional(&ctx, &d).unwrap();
                let ur = u.directional(&ctx, &d).unwrap();
                for spin in 0..2 {
                    assert!(
                        rr.relaxed
                            .density
                            .axpy(-2., &ur.relaxed.density[spin])
                            .unwrap()
                            .max_abs()
                            < 2e-8
                    );
                    assert!(
                        rr.relaxed
                            .fock
                            .axpy(-1., &ur.relaxed.fock[spin])
                            .unwrap()
                            .max_abs()
                            < 2e-8
                    );
                }
                assert!((rr.energy_derivative - ur.energy_derivative).abs() < 2e-8);
                let rh = r.hessian(&ctx).unwrap();
                let uh = u.hessian(&ctx).unwrap();
                invariants(&mol, &uh);
                assert!(rh.matrix.axpy(-1., &uh.matrix).unwrap().max_abs() < 2e-8);
            }
        }
    }
}

#[test]
fn multioccupied_point_gaussian_dense_direct_all_columns_match_gradients() {
    let ctx = Ctx::new();
    let (mol, basis) = system(true);
    for gaussian in [false, true] {
        let nuclei = model(&mol, gaussian);
        let mut results = Vec::new();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            for direct in [false, true] {
                let r = Reference::new(&ctx, &mol, &basis, settings(direct), convention, &nuclei)
                    .unwrap();
                let h = r.hessian(&ctx).unwrap();
                invariants(&mol, &h);
                let g = gradient::rohf(&ctx, &mol, &basis, r.state()).unwrap();
                for (a, b) in g
                    .components
                    .iter()
                    .flatten()
                    .zip(h.gradient.iter().flatten())
                {
                    assert!((a - b).abs() < 1e-8);
                }
                check_columns(&ctx, &mol, &basis, &nuclei, direct, convention, &h);
                results.push(h);
            }
        }
        assert!(
            results[0]
                .matrix
                .axpy(-1., &results[1].matrix)
                .unwrap()
                .max_abs()
                < 2e-8
        );
        for h in results.iter().skip(1) {
            assert!(h.matrix.axpy(-1., &results[0].matrix).unwrap().max_abs() < 2e-8);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cartesian_and_pure_d_shell_hessians_match_all_gradient_columns() {
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let ctx = Ctx::new();
        let (mol, _) = system(false);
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
                name: "native X2C d-shell Hessian".into(),
                shells,
            };
            for gaussian in [false, true] {
                let nuclei = model(&mol, gaussian);
                let r = Reference::new(&ctx, &mol, &basis, settings(false), convention, &nuclei)
                    .unwrap();
                let h = r.hessian(&ctx).unwrap();
                invariants(&mol, &h);
                check_columns(&ctx, &mol, &basis, &nuclei, false, convention, &h);
            }
        }
    }
}

#[test]
fn worker_identity_reference_reuse_and_independent_output_ownership() {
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
                        let r = Reference::new(
                            &ctx,
                            &mol,
                            &basis,
                            settings(false),
                            convention,
                            &model(&mol, gaussian),
                        )
                        .unwrap();
                        let h = r.hessian(&ctx).unwrap();
                        invariants(&mol, &h);
                        assert_eq!(bits(&h), bits(&r.hessian(&ctx).unwrap()));
                        drop(r);
                        assert_eq!(ctx.memory().used(), OUTPUT_BYTES);
                        let result = bits(&h);
                        drop(h);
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
fn full_occupation_and_coincident_gaussian_nuclei_remain_finite() {
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let ctx = Ctx::new();
        // One full spin with the other only partly occupied exercises a genuinely
        // coupled response with an empty alpha occupied-virtual block.
        let (open, _) = system(false);
        let partial = Molecule::new(open.atoms, 0, 2).unwrap();
        let partial_basis = BasisSet::build("STO-3G", &partial).unwrap();
        for gaussian in [false, true] {
            let nuclei = model(&partial, gaussian);
            let r = Reference::new(
                &ctx,
                &partial,
                &partial_basis,
                settings(false),
                convention,
                &nuclei,
            )
            .unwrap();
            assert_eq!(r.state().occupation().alpha, partial_basis.n_functions());
            let h = r.hessian(&ctx).unwrap();
            invariants(&partial, &h);
            check_columns(
                &ctx,
                &partial,
                &partial_basis,
                &nuclei,
                false,
                convention,
                &h,
            );
        }
        let mol = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for gaussian in [false, true] {
            let r = Reference::new(
                &ctx,
                &mol,
                &basis,
                settings(false),
                convention,
                &model(&mol, gaussian),
            )
            .unwrap();
            let h = r.hessian(&ctx).unwrap();
            assert!(h.matrix.max_abs() < 1e-8);
            invariants(&mol, &h);
            assert!(h.iterations.iter().all(|&n| n == 0));
        }
        let mol = Molecule::new(
            vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(); 2],
            0,
            1,
        )
        .unwrap();
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        basis.shells.truncate(1);
        let nuclei = NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&[Length::bohr(0.5); 2]).unwrap(),
        );
        let r = Reference::new(&ctx, &mol, &basis, settings(false), convention, &nuclei).unwrap();
        let h = r.hessian(&ctx).unwrap();
        invariants(&mol, &h);
        check_columns(&ctx, &mol, &basis, &nuclei, false, convention, &h);
    }
}

#[test]
fn exact_short_parent_and_occupied_admission_release_every_reservation() {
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
    let exact = Ctx::new().with_memory_limit(PEAK_BYTES);
    let h = r.hessian(&exact).unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    drop(h);
    let short = Ctx::new().with_memory_limit(PEAK_BYTES - 1);
    assert_eq!(
        r.hessian(&short.child("nested")).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(r.hessian(&exact).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(r.hessian(&exact).unwrap_err().code(), "CANCELLED");
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn live_cancellation_edges_and_no_repeated_scf() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Sink {
        ctx: Ctx,
        target: &'static str,
        edge: u8,
        scf: Mutex<usize>,
        hits: Mutex<usize>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                *self.scf.lock().unwrap() += 1;
            }
            let kind = match p.detail {
                Detail::Enter => 0,
                Detail::Leave { .. } => 1,
                _ => 2,
            };
            if p.stage.ends_with(self.target) && kind == self.edge {
                *self.hits.lock().unwrap() += 1;
                self.ctx.cancel_token().cancel();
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
    for (target, edge) in [
        ("x2c/rohf-hessian", 0),
        ("x2c/rohf-hessian", 1),
        ("x2c/rohf-hessian-response", 2),
        ("x2c/rohf-hessian-integrals", 2),
        ("x2c/molecular-mixed", 0),
        ("x2c/molecular-mixed", 1),
        ("never", 0),
    ] {
        let base = Ctx::new().with_memory_limit(PEAK_BYTES);
        let sink = Arc::new(Sink {
            ctx: base.clone(),
            target,
            edge,
            scf: Mutex::new(0),
            hits: Mutex::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let result = r.hessian(&ctx);
        if target == "never" {
            drop(result.unwrap());
        } else {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
            assert!(*sink.hits.lock().unwrap() > 0);
        }
        assert_eq!(*sink.scf.lock().unwrap(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}
