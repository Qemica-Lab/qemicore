//! Native X2C KS Hessians checked against independent analytic gradients.
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_dft::{
    functional::{
        Density, Functional, Value,
        b3lyp::B3lyp,
        kernel::LinearizedValue,
        lda::Svwn,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::{GridSettings, MolecularGrid},
    x2c::{
        GaussianNuclei, NuclearModel, Spin,
        response::{Reference, hessian::Hessian},
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::x2c::Settings;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

fn system(open: bool) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new(if open { "Li" } else { "He" }, Point::bohr(-0.6, 0.1, -0.2)).unwrap(),
            Atom::new("H", Point::bohr(1.7, -0.2, 0.3)).unwrap(),
        ],
        1,
        if open { 2 } else { 1 },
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
fn grid_settings(prune: bool) -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune,
    }
}
fn grid(ctx: &Ctx, mol: &Molecule, prune: bool) -> MolecularGrid {
    MolecularGrid::build(ctx, mol, grid_settings(prune)).unwrap()
}
fn functional(index: usize) -> Box<dyn Functional> {
    match index {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        3 => Box::new(B3lyp),
        _ => Box::new(
            Mixture::new(
                "PBE0",
                if index == 4 { 0.2 } else { 0.6 },
                &[(0.6, "pbe-x"), (0.7, "pbe-c")],
            )
            .unwrap(),
        ),
    }
}
fn model(mol: &Molecule, finite: bool) -> NuclearModel {
    if finite {
        NuclearModel::Gaussian(
            GaussianNuclei::from_rms_radii(&vec![Length::bohr(0.1); mol.len()]).unwrap(),
        )
    } else {
        NuclearModel::Point
    }
}
fn seed(atoms: usize, coordinate: usize) -> Vec<[f64; 3]> {
    let mut d = vec![[0.; 3]; atoms];
    d[coordinate / 3][coordinate % 3] = 1.;
    d
}
fn moved(mol: &Molecule, basis: &BasisSet, coordinate: usize, step: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    let p = &mut m.atoms[coordinate / 3].position;
    match coordinate % 3 {
        0 => p.x += step,
        1 => p.y += step,
        _ => p.z += step,
    }
    let mut b = basis.clone();
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tol, "matrix defect {error:e} > {tol:e}");
}
fn identities(h: &Hessian<'_>, atoms: usize) {
    assert!(h.matrix.is_symmetric(0.));
    assert_eq!(h.matrix.rows(), 3 * atoms);
    assert!(h.asymmetry < 2e-8, "asymmetry {:e}", h.asymmetry);
    assert!(
        h.translational_residual < 2e-8,
        "translation {:e}",
        h.translational_residual
    );
    assert!(h.metric_residual < 2e-8);
    assert!(h.energy_consistency < 1e-7);
    assert_eq!(h.iterations.len(), 3 * atoms);
    assert_eq!(h.residuals.len(), 3 * atoms);
    assert!(
        h.residuals
            .iter()
            .all(|&r| r <= qemicore_scf::cpks::TOLERANCE)
    );
}
fn bits(h: &Hessian<'_>) -> Vec<u64> {
    let mut out = vec![
        h.asymmetry.to_bits(),
        h.translational_residual.to_bits(),
        h.energy_consistency.to_bits(),
        h.metric_residual.to_bits(),
    ];
    out.extend(
        h.matrix
            .as_slice()
            .iter()
            .chain(h.gradient.iter().flatten())
            .chain(&h.residuals)
            .map(|v| v.to_bits()),
    );
    out.extend(h.iterations.iter().map(|&v| v as u64));
    out
}
// The established native analytic gradient reconverges the actual displaced
// X2C KS state; no mixed integrals, second-order XC tables or CPKS are used.
#[allow(clippy::too_many_arguments)]
fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    spin: Spin,
    index: usize,
    nuclei: &NuclearModel,
    direct: bool,
    prune: bool,
) -> Vec<[f64; 3]> {
    qemicore_dft::x2c::gradient::run_with_nuclei(
        ctx,
        mol,
        basis,
        settings(direct),
        spin,
        functional(index),
        grid_settings(prune),
        nuclei,
    )
    .unwrap()
    .gradient
    .components
}
#[allow(clippy::too_many_arguments)]
fn compare_columns(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    spin: Spin,
    index: usize,
    nuclei: &NuclearModel,
    direct: bool,
    prune: bool,
    hessian: &Hessian<'_>,
) {
    // Preset: every entry at BOTH steps, no best-step selection or SCF retuning.
    for a in 0..3 * mol.len() {
        for step in [2e-4, 1e-4] {
            let (mp, bp) = moved(mol, basis, a, step);
            let (mm, bm) = moved(mol, basis, a, -step);
            let gp = gradient(ctx, &mp, &bp, spin, index, nuclei, direct, prune);
            let gm = gradient(ctx, &mm, &bm, spin, index, nuclei, direct, prune);
            for b in 0..3 * mol.len() {
                let fd = (gp[b / 3][b % 3] - gm[b / 3][b % 3]) / (2. * step);
                let got = hessian.matrix.get(b, a);
                assert!(
                    (fd - got).abs() < 5e-6,
                    "{spin:?} f={index} direct={direct} ({b},{a}) h={step}: {got} vs {fd}"
                );
            }
        }
    }
}

#[test]
fn lda_gga_hybrids_both_spins_nuclei_and_providers_match_every_gradient_column() {
    let ctx = Ctx::new();
    for open in [false, true] {
        let (mol, basis) = system(open);
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        for finite in [false, true] {
            let nuclei = model(&mol, finite);
            for index in 0..4 {
                let r = Reference::new_second_order(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    spin,
                    functional(index),
                    grid(&ctx, &mol, false),
                    &nuclei,
                )
                .unwrap();
                let h = r.hessian(&ctx).unwrap();
                identities(&h, mol.len());
                let g = gradient(&ctx, &mol, &basis, spin, index, &nuclei, false, false);
                for (a, b) in h.gradient.iter().flatten().zip(g.iter().flatten()) {
                    assert!((a - b).abs() < 2e-8);
                }
                compare_columns(&ctx, &mol, &basis, spin, index, &nuclei, false, false, &h);
                let d = Reference::new_second_order(
                    &ctx,
                    &mol,
                    &basis,
                    settings(true),
                    spin,
                    functional(index),
                    grid(&ctx, &mol, false),
                    &nuclei,
                )
                .unwrap();
                let dh = d.hessian(&ctx).unwrap();
                identities(&dh, mol.len());
                near(&h.matrix, &dh.matrix, 2e-8);
                compare_columns(&ctx, &mol, &basis, spin, index, &nuclei, true, false, &dh);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn multioccupied_polyatomic_and_radical_hessians_match_all_columns() {
    let ctx = Ctx::new();
    for spin in [Spin::Restricted, Spin::Unrestricted] {
        let (atoms, mult) = if spin == Spin::Restricted {
            (
                vec![
                    ("O", [0.1, -0.2, 0.3]),
                    ("H", [1.5, -0.1, 1.4]),
                    ("H", [-1.3, 0.2, 1.4]),
                ],
                1,
            )
        } else {
            (
                vec![
                    ("C", [0.1, -0.2, 0.3]),
                    ("H", [1.5, -0.1, 1.4]),
                    ("H", [-1.3, 0.2, 1.4]),
                    ("H", [0.2, 1.7, -0.8]),
                ],
                2,
            )
        };
        let mol = Molecule::new(
            atoms
                .into_iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).unwrap())
                .collect(),
            0,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for finite in [false, true] {
            let nuclei = model(&mol, finite);
            let r = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                settings(false),
                spin,
                functional(2),
                grid(&ctx, &mol, false),
                &nuclei,
            )
            .unwrap();
            let h = r.hessian(&ctx).unwrap();
            identities(&h, mol.len());
            assert!(r.state().alpha().n_occupied > 1 && r.state().beta().n_occupied > 1);
            let g = gradient(&ctx, &mol, &basis, spin, 2, &nuclei, false, false);
            for (a, b) in h.gradient.iter().flatten().zip(g.iter().flatten()) {
                assert!((a - b).abs() < 2e-8);
            }
            compare_columns(&ctx, &mol, &basis, spin, 2, &nuclei, false, false, &h);
        }
    }
}

#[test]
fn same_named_custom_pruned_grids_keep_their_actual_mixed_xc() {
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let nuclei = model(&mol, true);
    let mut matrices = Vec::new();
    for index in [4, 5] {
        let r = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(index),
            grid(&ctx, &mol, true),
            &nuclei,
        )
        .unwrap();
        let h = r.hessian(&ctx).unwrap();
        identities(&h, mol.len());
        compare_columns(
            &ctx,
            &mol,
            &basis,
            Spin::Restricted,
            index,
            &nuclei,
            false,
            true,
            &h,
        );
        matrices.push(h.matrix.clone());
    }
    assert!(matrices[0].axpy(-1., &matrices[1]).unwrap().max_abs() > 1e-5);
}

#[test]
fn cartesian_and_pure_d_shells_match_all_gradient_columns() {
    let ctx = Ctx::new();
    let (mol, _) = system(false);
    for pure in [false, true] {
        let shells = [(0, 0, 1.3), (0, 1, 0.7), (2, 0, 0.8)]
            .map(|(l, atom, exponent)| {
                let mut s =
                    Shell::new(l, vec![exponent], &[1.], mol.atoms[atom].position, atom).unwrap();
                s.pure = pure;
                s
            })
            .to_vec();
        let basis = BasisSet {
            name: "native X2C KS d-Hessian".into(),
            shells,
        };
        for finite in [false, true] {
            let nuclei = model(&mol, finite);
            let r = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                settings(false),
                Spin::Restricted,
                functional(2),
                grid(&ctx, &mol, false),
                &nuclei,
            )
            .unwrap();
            let h = r.hessian(&ctx).unwrap();
            identities(&h, mol.len());
            compare_columns(
                &ctx,
                &mol,
                &basis,
                Spin::Restricted,
                2,
                &nuclei,
                false,
                false,
                &h,
            );
        }
    }
}

struct Zero;
impl Functional for Zero {
    fn name(&self) -> &'static str {
        "native-zero-test"
    }
    fn exact_exchange(&self) -> f64 {
        1.
    }
    fn evaluate(&self, _: &Density) -> Value {
        Value::default()
    }
    fn linearize(&self, _: &Density, _: &Density) -> Result<LinearizedValue> {
        Ok(LinearizedValue::default())
    }
}

#[test]
fn exact_exchange_closed_empty_beta_and_full_spin_limits_match_hf() {
    let ctx = Ctx::new();
    for (charge, mult, spin) in [
        (1, 1, Spin::Restricted),
        (2, 2, Spin::Unrestricted),
        (0, 2, Spin::Unrestricted),
    ] {
        let (mut mol, _) = system(false);
        mol.charge = charge;
        mol.multiplicity = mult;
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for finite in [false, true] {
            let nuclei = model(&mol, finite);
            let r = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                settings(false),
                spin,
                Box::new(Zero),
                grid(&ctx, &mol, false),
                &nuclei,
            )
            .unwrap();
            let h = r.hessian(&ctx).unwrap();
            identities(&h, mol.len());
            let hf = qemicore_scf::x2c::response::unrestricted::Reference::new(
                &ctx,
                &mol,
                &basis,
                settings(false),
                &nuclei,
            )
            .unwrap();
            let expected = hf.hessian(&ctx).unwrap();
            near(&h.matrix, &expected.matrix, 2e-8);
            for (a, b) in h
                .gradient
                .iter()
                .flatten()
                .zip(expected.gradient.iter().flatten())
            {
                assert!((a - b).abs() < 2e-8);
            }
        }
    }
    let mol = Molecule::new(
        vec![Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for spin in [Spin::Restricted, Spin::Unrestricted] {
        let r = Reference::new_second_order(
            &ctx,
            &mol,
            &basis,
            settings(false),
            spin,
            functional(2),
            grid(&ctx, &mol, false),
            &model(&mol, true),
        )
        .unwrap();
        let h = r.hessian(&ctx).unwrap();
        identities(&h, 1);
        assert!(h.matrix.max_abs() < 2e-8);
    }
}

#[test]
fn first_order_bits_closed_spin_reduction_reference_reuse_and_worker_identity() {
    for open in [false, true] {
        for finite in [false, true] {
            let (mol, basis) = system(open);
            let nuclei = model(&mol, finite);
            let spin = if open {
                Spin::Unrestricted
            } else {
                Spin::Restricted
            };
            let evaluate = |workers| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let first = Reference::new(
                            &ctx,
                            &mol,
                            &basis,
                            settings(false),
                            spin,
                            functional(2),
                            grid(&ctx, &mol, false),
                            &nuclei,
                        )
                        .unwrap();
                        let r = Reference::new_second_order(
                            &ctx,
                            &mol,
                            &basis,
                            settings(false),
                            spin,
                            functional(2),
                            grid(&ctx, &mol, false),
                            &nuclei,
                        )
                        .unwrap();
                        assert_eq!(
                            first.state().energy_total().to_bits(),
                            r.state().energy_total().to_bits()
                        );
                        assert_eq!(first.fock(), r.fock());
                        assert_eq!(first.state().alpha().density, r.state().alpha().density);
                        let a = first.directional(&ctx, &seed(mol.len(), 2)).unwrap();
                        let b = r.directional(&ctx, &seed(mol.len(), 2)).unwrap();
                        assert_eq!(a.energy_derivative.to_bits(), b.energy_derivative.to_bits());
                        for i in 0..2 {
                            assert_eq!(a.relaxed.spin[i].density, b.relaxed.spin[i].density);
                            assert_eq!(a.relaxed.spin[i].fock, b.relaxed.spin[i].fock);
                        }
                        let h = r.hessian(&ctx).unwrap();
                        identities(&h, mol.len());
                        assert_eq!(bits(&h), bits(&r.hessian(&ctx).unwrap()));
                        if !open {
                            let u = Reference::new_second_order(
                                &ctx,
                                &mol,
                                &basis,
                                settings(false),
                                Spin::Unrestricted,
                                functional(2),
                                grid(&ctx, &mol, false),
                                &nuclei,
                            )
                            .unwrap();
                            near(&h.matrix, &u.hessian(&ctx).unwrap().matrix, 2e-8);
                        }
                        bits(&h)
                    })
            };
            let serial = evaluate(1);
            assert_eq!(serial, evaluate(2));
            assert_eq!(serial, evaluate(8));
        }
    }
}

#[test]
fn explicit_second_order_admission_and_owned_hessian_storage() {
    let source = Ctx::new();
    let (mol, basis) = system(false);
    let nuclei = model(&mol, true);
    for index in [0, 2] {
        // Vec cloning normalizes capacities; price the exact capacities that
        // subsequent cloned inputs transfer, not the grid builder's slack.
        let g = grid(&source, &mol, false).clone();
        let gga = functional(index).needs_gradient();
        let first = Reference::construction_workspace_bytes(
            &source,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            &nuclei,
            &g,
            gga,
        )
        .unwrap();
        let peak = Reference::second_order_construction_workspace_bytes(
            &source,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            &nuclei,
            &g,
            gga,
        )
        .unwrap();
        assert!(peak > first);
        for limit in [peak - 1, peak] {
            let ctx = Ctx::new().with_memory_limit(limit);
            let got = Reference::new_second_order(
                &ctx,
                &mol,
                &basis,
                settings(false),
                Spin::Restricted,
                functional(index),
                g.clone(),
                &nuclei,
            );
            if limit < peak {
                assert_eq!(got.unwrap_err().code(), "MEM_EXCEEDED");
            } else {
                drop(got.unwrap());
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let r = Reference::new(
        &source,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        functional(2),
        grid(&source, &mol, false),
        &nuclei,
    )
    .unwrap();
    assert_eq!(
        r.hessian_workspace_bytes().unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(r.hessian(&source).unwrap_err().code(), "UNSUPPORTED");
    drop(r);
    let r = Reference::new_second_order(
        &source,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        functional(2),
        grid(&source, &mol, false),
        &nuclei,
    )
    .unwrap();
    let peak = r.hessian_workspace_bytes().unwrap();
    assert!(peak >= 194 << 20);
    let low = Ctx::new().with_memory_limit(peak - 1);
    assert_eq!(r.hessian(&low).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(low.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(peak);
    let child = parent.reserve_memory(peak - 1).unwrap();
    assert_eq!(r.hessian(&child).unwrap_err().code(), "MEM_EXCEEDED");
    drop(child);
    assert_eq!(parent.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(peak);
    let held = Reservation::new(&ctx, 1 << 20).unwrap();
    assert_eq!(r.hessian(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    let h = r.hessian(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), 1 << 20);
    drop(r);
    assert_eq!(source.memory().used(), 0);
    identities(&h, mol.len());
    drop(h);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn live_cancellation_at_preparation_response_mixed_xc_and_final_edges() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Sink {
        ctx: Ctx,
        target: &'static str,
        leaving: bool,
        scf: Mutex<usize>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                *self.scf.lock().unwrap() += 1;
            }
            let edge = if self.target.ends_with("response") || self.target.ends_with("integrals") {
                // First and final progress callbacks for this two-atom case.
                p.iteration == Some(if self.leaving { 6 } else { 1 })
            } else if self.leaving {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if edge && p.stage.ends_with(self.target) {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let source = Ctx::new();
    let (mol, basis) = system(false);
    let nuclei = model(&mol, true);
    let r = Reference::new_second_order(
        &source,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        functional(2),
        grid(&source, &mol, false),
        &nuclei,
    )
    .unwrap();
    for target in [
        "xc-geometry-second-prepare",
        "x2c/ks-hessian",
        "x2c/ks-hessian-response",
        "x2c/ks-hessian-integrals",
        "x2c/molecular-mixed",
        "xc-geometry-second",
    ] {
        for leaving in [false, true] {
            let base = Ctx::new();
            let sink = Arc::new(Sink {
                ctx: base.clone(),
                target,
                leaving,
                scf: Mutex::new(0),
            });
            let ctx = base.with_progress(sink.clone());
            let result = if target.ends_with("prepare") {
                Reference::new_second_order(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    Spin::Restricted,
                    functional(2),
                    grid(&source, &mol, false),
                    &nuclei,
                )
                .map(drop)
            } else {
                r.hessian(&ctx).map(drop)
            };
            assert_eq!(
                result.unwrap_err().code(),
                "CANCELLED",
                "{target} leaving={leaving}"
            );
            assert_eq!(ctx.memory().used(), 0);
            assert_eq!(*sink.scf.lock().unwrap(), 0);
        }
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(r.hessian(&cancelled).unwrap_err().code(), "CANCELLED");
    assert_eq!(cancelled.memory().used(), 0);
}
