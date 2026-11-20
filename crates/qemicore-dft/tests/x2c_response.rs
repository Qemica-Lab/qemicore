//! Native X2C KS response: independent reconvergence, identities and resource guards.
use qemicore_basis::BasisSet;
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
        response::{Reference, Response},
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{driver::trace_product, x2c::Settings};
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
        _ => Box::new(B3lyp),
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
fn direction() -> [[f64; 3]; 2] {
    [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]]
}
fn moved(mol: &Molecule, basis: &BasisSet, t: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    for (a, d) in m.atoms.iter_mut().zip(direction()) {
        a.position.x += t * d[0];
        a.position.y += t * d[1];
        a.position.z += t * d[2];
    }
    let mut b = basis.clone();
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let defect = a.axpy(-1., b).unwrap().max_abs();
    assert!(defect < tol, "matrix defect {defect:e} exceeds {tol:e}");
}
fn delta(a: &Matrix<f64>, b: &Matrix<f64>, h: f64) -> Matrix<f64> {
    let d = a.axpy(-1., b).unwrap();
    d.axpy(0.5 / h - 1., &d).unwrap()
}
fn identities(r: &Reference<'_>, v: &Response<'_>) {
    let s = &r.state().hamiltonian.overlap;
    for (i, ch) in [r.state().alpha(), r.state().beta()]
        .into_iter()
        .enumerate()
    {
        let ds = &v.integrals.overlap_derivative;
        assert!(
            (trace_product(&v.relaxed.spin[i].density, s) + trace_product(&ch.density, ds)).abs()
                < 2e-8
        );
        let c = &ch.coefficients;
        let dc = &v.relaxed.spin[i].coefficients;
        let metric = dc
            .transpose()
            .matmul(s)
            .unwrap()
            .matmul(c)
            .unwrap()
            .axpy(1., &c.transpose().matmul(s).unwrap().matmul(dc).unwrap())
            .unwrap()
            .axpy(1., &c.transpose().matmul(ds).unwrap().matmul(c).unwrap())
            .unwrap();
        assert!(metric.max_abs() < 2e-8);
    }
    assert!(v.metric_residual < 2e-8);
    assert!(v.relaxed.residual <= qemicore_scf::cpks::TOLERANCE);
}
fn bits(r: &Response<'_>) -> Vec<u64> {
    let mut out = vec![
        r.energy_derivative.to_bits(),
        r.integrals.nuclear.value.to_bits(),
        r.integrals.nuclear.derivative.to_bits(),
        r.metric_residual.to_bits(),
        r.xc.energy_derivative.to_bits(),
        r.relaxed.residual.to_bits(),
        r.relaxed.iterations as u64,
    ];
    for m in [
        &r.integrals.overlap,
        &r.integrals.overlap_derivative,
        &r.integrals.core,
        &r.integrals.core_derivative,
    ] {
        out.extend(m.as_slice().iter().map(|v| v.to_bits()));
    }
    for i in 0..2 {
        for m in [
            &r.integrals.fock[i],
            &r.integrals.fock_derivative[i],
            &r.fock_explicit[i],
            &r.relaxed.spin[i].density,
            &r.relaxed.spin[i].coefficients,
            &r.relaxed.spin[i].fock,
            &r.relaxed.spin[i].mo_fock,
        ] {
            out.extend(m.as_slice().iter().map(|v| v.to_bits()));
        }
    }
    for m in [r.xc.potential.alpha(), r.xc.potential.beta()] {
        out.extend(m.as_slice().iter().map(|v| v.to_bits()));
    }
    out
}

#[test]
#[allow(clippy::too_many_lines)] // Keep the complete functional/model cross-product in one test.
fn lda_gga_hybrids_match_two_step_independent_spin_density_fock_and_energy() {
    let ctx = Ctx::new();
    for open in [false, true] {
        let (mol, basis) = system(open);
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        for finite in [false, true] {
            for index in 0..4 {
                let nuclei = model(&mol, finite);
                let r = Reference::new(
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
                let v = r.directional(&ctx, &direction()).unwrap();
                identities(&r, &v);
                for h in [1e-3, 5e-4] {
                    let (mp, bp) = moved(&mol, &basis, h);
                    let (mm, bm) = moved(&mol, &basis, -h);
                    let p = Reference::new(
                        &ctx,
                        &mp,
                        &bp,
                        settings(false),
                        spin,
                        functional(index),
                        grid(&ctx, &mp, false),
                        &nuclei,
                    )
                    .unwrap();
                    let m = Reference::new(
                        &ctx,
                        &mm,
                        &bm,
                        settings(false),
                        spin,
                        functional(index),
                        grid(&ctx, &mm, false),
                        &nuclei,
                    )
                    .unwrap();
                    let de = (p.state().energy_total() - m.state().energy_total()) / (2. * h);
                    assert!(
                        (v.energy_derivative - de).abs() < 5e-6,
                        "open={open} finite={finite} functional={index} h={h}: {} vs {de}",
                        v.energy_derivative
                    );
                    for (i, (ps, ms)) in [p.state().alpha(), p.state().beta()]
                        .into_iter()
                        .zip([m.state().alpha(), m.state().beta()])
                        .enumerate()
                    {
                        near(
                            &v.relaxed.spin[i].density,
                            &delta(&ps.density, &ms.density, h),
                            5e-6,
                        );
                        near(
                            &v.relaxed.spin[i].fock,
                            &delta(&p.fock()[i], &m.fock()[i], h),
                            5e-6,
                        );
                    }
                }
                let direct = Reference::new(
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
                let dv = direct.directional(&ctx, &direction()).unwrap();
                assert!((v.energy_derivative - dv.energy_derivative).abs() < 2e-8);
                for i in 0..2 {
                    near(
                        &v.relaxed.spin[i].density,
                        &dv.relaxed.spin[i].density,
                        2e-8,
                    );
                    near(&v.relaxed.spin[i].fock, &dv.relaxed.spin[i].fock, 2e-8);
                }
                let gradient = qemicore_dft::x2c::gradient::run_with_nuclei(
                    &ctx,
                    &mol,
                    &basis,
                    settings(false),
                    spin,
                    functional(index),
                    grid_settings(false),
                    &nuclei,
                )
                .unwrap();
                let projected: f64 = gradient
                    .gradient
                    .components
                    .iter()
                    .flatten()
                    .zip(direction().iter().flatten())
                    .map(|(g, d)| g * d)
                    .sum();
                assert!((v.energy_derivative - projected).abs() < 2e-8);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn closed_spin_reduction_translation_linearity_and_worker_bits() {
    for finite in [false, true] {
        for open in [false, true] {
            let (mol, basis) = system(open);
            let nuclei = model(&mol, finite);
            let evaluate = |threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        let ctx = Ctx::new();
                        let spin = if open {
                            Spin::Unrestricted
                        } else {
                            Spin::Restricted
                        };
                        let r = Reference::new(
                            &ctx,
                            &mol,
                            &basis,
                            settings(false),
                            spin,
                            functional(3),
                            grid(&ctx, &mol, false),
                            &nuclei,
                        )
                        .unwrap();
                        let v = r.directional(&ctx, &direction()).unwrap();
                        identities(&r, &v);
                        assert_eq!(bits(&v), bits(&r.directional(&ctx, &direction()).unwrap()));
                        let t = r.directional(&ctx, &[[0.3, -0.2, 0.1]; 2]).unwrap();
                        assert!(t.energy_derivative.abs() < 2e-8);
                        for s in &t.relaxed.spin {
                            assert!(s.density.max_abs() < 2e-8);
                            assert!(s.fock.max_abs() < 2e-8);
                        }
                        let scaled = r
                            .directional(&ctx, &direction().map(|v| v.map(|x| -0.4 * x)))
                            .unwrap();
                        assert!(
                            (scaled.energy_derivative + 0.4 * v.energy_derivative).abs() < 2e-8
                        );
                        for i in 0..2 {
                            assert!(
                                scaled.relaxed.spin[i]
                                    .density
                                    .axpy(0.4, &v.relaxed.spin[i].density)
                                    .unwrap()
                                    .max_abs()
                                    < 2e-8
                            );
                        }
                        if !open {
                            let u = Reference::new(
                                &ctx,
                                &mol,
                                &basis,
                                settings(false),
                                Spin::Unrestricted,
                                functional(3),
                                grid(&ctx, &mol, false),
                                &nuclei,
                            )
                            .unwrap();
                            let w = u.directional(&ctx, &direction()).unwrap();
                            for i in 0..2 {
                                near(&v.relaxed.spin[i].density, &w.relaxed.spin[i].density, 2e-8);
                            }
                            assert!((v.energy_derivative - w.energy_derivative).abs() < 2e-8);
                        }
                        bits(&v)
                    })
            };
            let serial = evaluate(1);
            assert_eq!(serial, evaluate(2));
            assert_eq!(serial, evaluate(8));
        }
    }
}

#[test]
fn same_named_custom_functionals_keep_actual_pruned_geometry_and_kernel() {
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let nuclei = model(&mol, true);
    let mut derivatives = Vec::new();
    for fraction in [0.2, 0.6] {
        let make = || -> Box<dyn Functional> {
            Box::new(
                Mixture::new(
                    "PBE0",
                    fraction,
                    &[(1. - fraction, "pbe-x"), (0.7, "pbe-c")],
                )
                .unwrap(),
            )
        };
        let r = Reference::new(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            make(),
            grid(&ctx, &mol, true),
            &nuclei,
        )
        .unwrap();
        let v = r.directional(&ctx, &direction()).unwrap();
        derivatives.push(v.energy_derivative);
        for h in [1e-3, 5e-4] {
            let (mp, bp) = moved(&mol, &basis, h);
            let (mm, bm) = moved(&mol, &basis, -h);
            let p = Reference::new(
                &ctx,
                &mp,
                &bp,
                settings(false),
                Spin::Restricted,
                make(),
                grid(&ctx, &mp, true),
                &nuclei,
            )
            .unwrap();
            let m = Reference::new(
                &ctx,
                &mm,
                &bm,
                settings(false),
                Spin::Restricted,
                make(),
                grid(&ctx, &mm, true),
                &nuclei,
            )
            .unwrap();
            assert!(
                (v.energy_derivative
                    - (p.state().energy_total() - m.state().energy_total()) / (2. * h))
                    .abs()
                    < 5e-6
            );
            for i in 0..2 {
                near(
                    &v.relaxed.spin[i].fock,
                    &delta(&p.fock()[i], &m.fock()[i], h),
                    5e-6,
                );
            }
        }
    }
    assert!((derivatives[0] - derivatives[1]).abs() > 1e-5);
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
fn cartesian_and_pure_d_shells_match_two_step_native_reconvergence() {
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
            name: "native X2C KS d-response".into(),
            shells,
        };
        for finite in [false, true] {
            let nuclei = model(&mol, finite);
            let r = Reference::new(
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
            let v = r.directional(&ctx, &direction()).unwrap();
            identities(&r, &v);
            // Retain the coarse probes as well as all three refined steps.
            // The pure/Gaussian case has a sharply curved sampled GGA Fock;
            // its coarse differences are not accurate.
            let mut fock_errors = Vec::new();
            for h in [1e-3, 5e-4, 2e-4, 1e-4, 5e-5] {
                let (mp, bp) = moved(&mol, &basis, h);
                let (mm, bm) = moved(&mol, &basis, -h);
                let p = Reference::new(
                    &ctx,
                    &mp,
                    &bp,
                    settings(false),
                    Spin::Restricted,
                    functional(2),
                    grid(&ctx, &mp, false),
                    &nuclei,
                )
                .unwrap();
                let m = Reference::new(
                    &ctx,
                    &mm,
                    &bm,
                    settings(false),
                    Spin::Restricted,
                    functional(2),
                    grid(&ctx, &mm, false),
                    &nuclei,
                )
                .unwrap();
                let dp = v.relaxed.spin[0]
                    .density
                    .axpy(
                        -1.,
                        &delta(&p.state().alpha().density, &m.state().alpha().density, h),
                    )
                    .unwrap()
                    .max_abs();
                let df = v.relaxed.spin[0]
                    .fock
                    .axpy(-1., &delta(&p.fock()[0], &m.fock()[0], h))
                    .unwrap()
                    .max_abs();
                fock_errors.push(df);
                assert!(dp < 5e-6);
                if h <= 2e-4 {
                    assert!(df < 5e-6, "pure={pure} finite={finite} h={h}: {df:e}");
                }
                assert!(
                    (v.energy_derivative
                        - (p.state().energy_total() - m.state().energy_total()) / (2. * h))
                        .abs()
                        < 5e-6
                );
            }
            if pure && finite {
                // O(h²) convergence at both successive halvings, not a best-step
                // selection or a looser gate for this more sensitive fixture.
                assert!(fock_errors[3] < 0.3 * fock_errors[2]);
                assert!(fock_errors[4] < 0.3 * fock_errors[3]);
            }
        }
    }
}

#[test]
fn custom_functional_guards_do_not_hide_missing_kernels_or_spin_asymmetry() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    struct Custom {
        exchange: Arc<AtomicU64>,
        asymmetric: bool,
    }
    impl Functional for Custom {
        fn name(&self) -> &'static str {
            "PBE0"
        }
        fn exact_exchange(&self) -> f64 {
            f64::from_bits(self.exchange.load(Ordering::SeqCst))
        }
        fn evaluate(&self, d: &Density) -> Value {
            if self.asymmetric {
                Value {
                    e: 0.03 * d.rho_alpha,
                    v_rho_alpha: 0.03,
                    ..Value::default()
                }
            } else {
                Value::default()
            }
        }
    }
    let ctx = Ctx::new();
    let (mol, basis) = system(false);
    let make = |exchange, asymmetric| {
        Box::new(Custom {
            exchange,
            asymmetric,
        }) as Box<dyn Functional>
    };
    for x in [f64::NAN, -0.1, 1.1] {
        let exchange = Arc::new(AtomicU64::new(x.to_bits()));
        assert_eq!(
            Reference::new(
                &ctx,
                &mol,
                &basis,
                settings(false),
                Spin::Restricted,
                make(exchange, false),
                grid(&ctx, &mol, false),
                &NuclearModel::Point
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
    }
    let exchange = Arc::new(AtomicU64::new(1.0_f64.to_bits()));
    assert_eq!(
        Reference::new(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            make(exchange.clone(), true),
            grid(&ctx, &mol, false),
            &NuclearModel::Point
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let r = Reference::new(
        &ctx,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        make(exchange.clone(), false),
        grid(&ctx, &mol, false),
        &NuclearModel::Point,
    )
    .unwrap();
    let used = ctx.memory().used();
    assert_eq!(
        r.directional(&ctx, &direction()).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), used);
    exchange.store(0.5_f64.to_bits(), Ordering::SeqCst);
    assert_eq!(
        r.directional(&ctx, &direction()).unwrap_err().code(),
        "INVALID_INPUT"
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_exchange_limit_empty_beta_and_full_spin_spaces_reduce_to_hf() {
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
            for direct in [false, true] {
                let nuclei = model(&mol, finite);
                let r = Reference::new(
                    &ctx,
                    &mol,
                    &basis,
                    settings(direct),
                    spin,
                    Box::new(Zero),
                    grid(&ctx, &mol, false),
                    &nuclei,
                )
                .unwrap();
                let v = r.directional(&ctx, &direction()).unwrap();
                identities(&r, &v);
                let hf = qemicore_scf::x2c::response::unrestricted::Reference::new(
                    &ctx,
                    &mol,
                    &basis,
                    settings(direct),
                    &nuclei,
                )
                .unwrap();
                let hv = hf.directional(&ctx, &direction()).unwrap();
                assert!((v.energy_derivative - hv.energy_derivative).abs() < 2e-8);
                for i in 0..2 {
                    near(
                        &v.relaxed.spin[i].density,
                        &hv.relaxed.spin[i].density,
                        2e-8,
                    );
                    near(&v.relaxed.spin[i].fock, &hv.relaxed.spin[i].fock, 2e-8);
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)] // Check construction and retained-output admission together.
fn construction_direction_admission_owned_outputs_and_invalid_inputs() {
    let (mol, basis) = system(false);
    let nuclei = model(&mol, true);
    let source = Ctx::new();
    let peak = Reference::construction_workspace_bytes(
        &source,
        &mol,
        &basis,
        settings(false),
        Spin::Restricted,
        &nuclei,
        &grid(&source, &mol, false),
        true,
    )
    .unwrap();
    for limit in [peak - 1, peak] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let got = Reference::new(
            &ctx,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(2),
            grid(&source, &mol, false),
            &nuclei,
        );
        if limit < peak {
            assert_eq!(got.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            drop(got.unwrap());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let exact = Ctx::new().with_memory_limit(peak);
    let held = Reservation::new(&exact, 1 << 20).unwrap();
    assert_eq!(
        Reference::new(
            &exact,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(2),
            grid(&source, &mol, false),
            &nuclei
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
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
    let direction_peak = r.workspace_bytes().unwrap();
    let short = Ctx::new().with_memory_limit(direction_peak - 1);
    assert_eq!(
        r.directional(&short, &direction()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(direction_peak);
    let child = parent.reserve_memory(direction_peak - 1).unwrap();
    assert_eq!(
        r.directional(&child, &direction()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(child);
    assert_eq!(parent.memory().used(), 0);
    let out = Ctx::new().with_memory_limit(direction_peak);
    let v = r.directional(&out, &direction()).unwrap();
    let retained = out.memory().used();
    assert!(retained >= 4 << 20);
    assert_eq!(
        r.directional(&out, &direction()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    for bad in [vec![], vec![[f64::NAN; 3]; 2], vec![[f64::INFINITY; 3]; 2]] {
        assert!(r.directional(&source, &bad).is_err());
    }
    drop(r);
    assert_eq!(source.memory().used(), 0);
    assert!(!bits(&v).is_empty());
    assert_eq!(out.memory().used(), retained);
    drop(v);
    assert_eq!(out.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        Reference::new(
            &exact,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(2),
            grid(&source, &mol, false),
            &nuclei
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    let (other, _) = moved(&mol, &basis, 0.1);
    assert_eq!(
        Reference::new(
            &source,
            &mol,
            &basis,
            settings(false),
            Spin::Restricted,
            functional(2),
            grid(&source, &other, false),
            &nuclei
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert!(
        Reference::new(
            &source,
            &mol,
            &basis,
            Settings {
                max_iterations: 1,
                ..settings(false)
            },
            Spin::Restricted,
            functional(2),
            grid(&source, &mol, false),
            &nuclei
        )
        .is_err()
    );
    assert_eq!(source.memory().used(), 0);
}

#[test]
fn live_cancellation_at_both_outer_edges_and_no_repeated_scf() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{Arc, Mutex};
    struct Sink {
        base: Ctx,
        stage: &'static str,
        leaving: bool,
        cancel: bool,
        scf: Mutex<usize>,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                *self.scf.lock().unwrap() += 1;
            }
            let edge = if self.leaving {
                matches!(p.detail, Detail::Leave { .. })
            } else {
                matches!(p.detail, Detail::Enter)
            };
            if self.cancel && edge && p.stage.ends_with(self.stage) {
                self.base.cancel_token().cancel();
            }
        }
    }
    let (mol, basis) = system(false);
    let source = Ctx::new();
    let nuclei = model(&mol, true);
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
    for stage in ["x2c/ks-response-reference", "x2c/ks-response", "scf/x2c/ks"] {
        for leaving in [false, true] {
            for cancel in [false, true] {
                let base = Ctx::new();
                let sink = Arc::new(Sink {
                    base: base.clone(),
                    stage,
                    leaving,
                    cancel,
                    scf: Mutex::new(0),
                });
                let ctx = base.with_progress(sink.clone());
                let constructing = stage != "x2c/ks-response";
                let result = if constructing {
                    Reference::new(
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
                    r.directional(&ctx, &direction()).map(drop)
                };
                if cancel {
                    assert_eq!(
                        result.unwrap_err().code(),
                        "CANCELLED",
                        "{stage} leaving={leaving}"
                    );
                } else {
                    result.unwrap();
                }
                if !constructing {
                    assert_eq!(*sink.scf.lock().unwrap(), 0);
                }
                assert_eq!(ctx.memory().used(), 0);
            }
        }
    }
}
