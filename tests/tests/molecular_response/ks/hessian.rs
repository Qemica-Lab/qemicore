//! Shared-reference Hessian, normal-mode and IR consumers. No JobSpec dispatch.
use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_dft::molecular::Reference as NativeReference;
use qemicore_opt::vibrations;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

struct Observer {
    watcher: Ctx,
    iterations: AtomicUsize,
    armed: AtomicBool,
    cancel_stage: &'static str,
}
impl ProgressSink for Observer {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.iterations.fetch_add(1, Ordering::Relaxed);
        }
        if self.armed.load(Ordering::Relaxed)
            && event.stage.ends_with(self.cancel_stage)
            && matches!(event.detail, Detail::None)
        {
            self.watcher.cancel_token().cancel();
        }
    }
}
fn observed(stage: &'static str) -> (Ctx, Arc<Observer>) {
    let ctx = Ctx::new().with_memory_limit(256 << 20);
    let observer = Arc::new(Observer {
        watcher: ctx.clone(),
        iterations: AtomicUsize::new(0),
        armed: AtomicBool::new(false),
        cancel_stage: stage,
    });
    (ctx.with_progress(observer.clone()), observer)
}
fn second<'a>(
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    index: usize,
    spin: Spin,
) -> KohnShamReference<'a> {
    KohnShamReference::new_second_order(
        ctx,
        mol,
        basis,
        functional(index),
        MolecularGrid::build(ctx, mol, settings()).unwrap(),
        spin,
    )
    .unwrap()
}

// This oracle uses ordinary value SCFs and position integrals, no response or
// second-order constructor. Charged dipoles are moved back to coordinate zero.
fn ordinary_dipole(ctx: &Ctx, mol: &Molecule, index: usize, spin: Spin) -> [f64; 3] {
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let xc = XcContribution::new(ctx, mol, &basis, functional(index), settings()).unwrap();
    let mut controls = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    controls.stability.mode = qemicore_scf::stability::StabilityMode::Off;
    let density = match spin {
        Spin::Restricted => {
            rhf::run_with(ctx, mol, &basis, &MdEngine, controls, Some(&xc))
                .unwrap()
                .density
        }
        Spin::Unrestricted => {
            let state = uhf::run_with(ctx, mol, &basis, &MdEngine, controls, Some(&xc)).unwrap();
            state.alpha.density.axpy(1., &state.beta.density).unwrap()
        }
    };
    let value = dipole(ctx, &MdEngine, mol, &basis, &density).unwrap();
    std::array::from_fn(|k| value.au[k] + f64::from(mol.charge) * value.origin[k])
}

#[test]
fn second_order_adapter_preserves_actual_mixtures_and_first_response_bits() {
    let ctx = Ctx::new();
    for open in [false, true] {
        let mol = molecule(open);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        let mut matrices = Vec::new();
        for index in [2, 3] {
            let first = reference(&ctx, &mol, &basis, index, spin);
            assert_eq!(first.hessian().unwrap_err().code(), "UNSUPPORTED");
            assert_eq!(
                first.hessian_workspace_bytes().unwrap_err().code(),
                "UNSUPPORTED"
            );
            let r = second(&ctx, &mol, &basis, index, spin);
            assert_eq!(
                first.state().energy_total().to_bits(),
                r.state().energy_total().to_bits()
            );
            assert_eq!(first.grid_points(), r.grid_points());
            assert_eq!(
                bits(&first.dipole(&seeds()).unwrap()),
                bits(&r.dipole(&seeds()).unwrap())
            );
            let native = NativeReference::new_second_order(
                &ctx,
                &mol,
                &basis,
                functional(index),
                MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
                spin,
            )
            .unwrap();
            let got = r.hessian().unwrap();
            let expected = native.hessian().unwrap();
            assert_eq!(
                got.matrix
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .matrix
                    .as_slice()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(got.iterations, expected.iterations);
            assert_eq!(
                got.residuals
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .residuals
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            matrices.push(got.matrix.as_slice().to_vec());
        }
        assert!(
            matrices[0]
                .iter()
                .zip(&matrices[1])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn analytic_modes_and_isotope_ir_reuse_one_ks_scf_and_match_value_differences() {
    let oracle = Ctx::new();
    for open in [false, true] {
        let mut mol = super::super::water();
        if open {
            mol.charge = 1;
            mol.multiplicity = 2;
        }
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        for index in [0, 1] {
            let (ctx, observer) = observed("unused-stage");
            let r = second(&ctx, &mol, &basis, index, spin);
            let count = observer.iterations.load(Ordering::Relaxed);
            assert!(count > 0);
            let retained = ctx.memory().used();
            let hessian = r.hessian().unwrap();
            assert_eq!(
                ctx.memory().used(),
                retained + qemicore_dft::molecular::hessian::OUTPUT_BYTES
            );
            assert!(
                hessian
                    .residuals
                    .iter()
                    .all(|&v| v <= qemicore_scf::cpks::TOLERANCE)
            );
            let modes = vibrations::run(&ctx, &mol, &hessian.matrix).unwrap();
            assert!(modes.wavenumbers.iter().any(|&w| w > 0.));
            let mut original: Option<(Vec<f64>, vibrations::Infrared)> = None;
            let masses = qemicore_mol::molecule::masses_u(&mol, None).unwrap();
            let heavier = masses.iter().map(|m| 2. * m).collect::<Vec<_>>();
            let isotope =
                vibrations::run_with_masses(&ctx, &mol, &hessian.matrix, &heavier).unwrap();
            for (mass_index, modes) in [&modes, &isotope].into_iter().enumerate() {
                let analytic = vibrations::infrared_response(&ctx, &mol, modes, |_, d| {
                    Ok(r.dipole(d)?.dipole.fixed_origin_derivative)
                })
                .unwrap();
                assert_eq!(
                    analytic.bands.evaluations,
                    modes.wavenumbers.iter().filter(|&&w| w > 0.).count()
                );
                // Predeclared independent gates at BOTH steps; never select the
                // closer displacement. Fixed-origin derivatives also test the ion.
                for step in [2e-4, 1e-4] {
                    let numerical = vibrations::infrared(&oracle, &mol, modes, step, |c, m| {
                        Ok(ordinary_dipole(c, m, index, spin))
                    })
                    .unwrap();
                    assert_eq!(numerical.evaluations, 2 * analytic.bands.evaluations);
                    for (a, b) in analytic
                        .bands
                        .dipole_derivatives
                        .iter()
                        .zip(&numerical.dipole_derivatives)
                    {
                        match (a, b) {
                            (Some(a), Some(b)) => {
                                for k in 0..3 {
                                    assert!((a[k] - b[k]).abs() < 2e-7);
                                }
                            }
                            (None, None) => (),
                            _ => panic!("positive-mode selection disagrees"),
                        }
                    }
                    for (a, b) in analytic
                        .bands
                        .intensities
                        .iter()
                        .zip(&numerical.intensities)
                    {
                        if let (Some(a), Some(b)) = (a, b) {
                            assert!(
                                (a - b).abs() < 2e-7 + 2e-4 * b.abs(),
                                "open={open} functional={index} isotope={mass_index} step={step}: {a} vs {b}"
                            );
                        }
                    }
                }
                if let Some((frequencies, bands)) = &original {
                    doubled_masses(frequencies, bands, modes, &analytic.bands);
                } else {
                    original = Some((modes.wavenumbers.clone(), analytic.bands.clone()));
                }
                assert_eq!(observer.iterations.load(Ordering::Relaxed), count);
            }
            assert_eq!(
                ctx.memory().used(),
                retained + qemicore_dft::molecular::hessian::OUTPUT_BYTES
            );
            drop(hessian);
            assert_eq!(ctx.memory().used(), retained);
            drop(r);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

fn doubled_masses(
    frequencies: &[f64],
    original: &vibrations::Infrared,
    modes: &vibrations::Vibrations,
    actual: &vibrations::Infrared,
) {
    assert_eq!(frequencies.len(), modes.wavenumbers.len());
    assert_eq!(original.intensities.len(), actual.intensities.len());
    for (a, b) in frequencies.iter().zip(&modes.wavenumbers) {
        assert!((a / 2_f64.sqrt() - b).abs() < 1e-7);
    }
    for (a, b) in original.intensities.iter().zip(&actual.intensities) {
        if let (Some(a), Some(b)) = (a, b) {
            assert!((a / 2. - b).abs() < 1e-7 + 1e-9 * a.abs());
        }
    }
}

#[test]
fn second_order_adapter_admits_construction_hessian_and_live_ir_separately() {
    let mol = molecule(true);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for shortage in [1, 0] {
        let ctx = Ctx::new().with_memory_limit(256 << 20);
        let grid = MolecularGrid::build(&ctx, &mol, settings()).unwrap();
        let peak = NativeReference::second_order_construction_workspace_bytes(
            &grid,
            basis.n_functions(),
            true,
        )
        .unwrap();
        let hold = Reservation::new(&ctx, (256 << 20) - peak + shortage).unwrap();
        let result = KohnShamReference::new_second_order(
            &ctx,
            &mol,
            &basis,
            functional(1),
            grid,
            Spin::Unrestricted,
        );
        if shortage == 1 {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            drop(result.unwrap());
        }
        drop(hold);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(256 << 20);
    let r = second(&ctx, &mol, &basis, 1, Spin::Unrestricted);
    let retained = ctx.memory().used();
    let peak = r.hessian_workspace_bytes().unwrap();
    for shortage in [1, 0] {
        let hold = Reservation::new(&ctx, (256 << 20) - retained - peak + shortage).unwrap();
        let result = r.hessian();
        if shortage == 1 {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            let hessian = result.unwrap();
            assert_eq!(
                ctx.memory().used(),
                (256 << 20) - peak + qemicore_dft::molecular::hessian::OUTPUT_BYTES
            );
            drop(hessian);
        }
        drop(hold);
        assert_eq!(ctx.memory().used(), retained);
    }
    let hessian = r.hessian().unwrap();
    let output = ctx.memory().used();
    let dipole_peak = r.workspace_bytes().unwrap();
    for shortage in [1, 0] {
        let hold = Reservation::new(&ctx, (256 << 20) - output - dipole_peak + shortage).unwrap();
        let result = r.dipole(&seeds());
        if shortage == 1 {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            result.unwrap();
        }
        drop(hold);
        assert_eq!(ctx.memory().used(), output);
    }
    drop(hessian);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn second_order_adapter_live_cancellation_and_thread_bits() {
    let mol = molecule(true);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for stage in ["analytic-ks-hessian-response", "analytic-ks-hessian-mixed"] {
        let (ctx, observer) = observed(stage);
        let r = second(&ctx, &mol, &basis, 1, Spin::Unrestricted);
        let count = observer.iterations.load(Ordering::Relaxed);
        let retained = ctx.memory().used();
        observer.armed.store(true, Ordering::Relaxed);
        assert_eq!(r.hessian().unwrap_err().code(), "CANCELLED");
        assert_eq!(observer.iterations.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), retained);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut expected = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| {
            let ctx = Ctx::new();
            let r = second(&ctx, &mol, &basis, 1, Spin::Unrestricted);
            let hessian = r.hessian().unwrap();
            let modes = vibrations::run(&ctx, &mol, &hessian.matrix).unwrap();
            let infrared = vibrations::infrared_response(&ctx, &mol, &modes, |_, d| {
                Ok(r.dipole(d)?.dipole.fixed_origin_derivative)
            })
            .unwrap();
            let mut result = hessian
                .matrix
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>();
            result.extend(modes.wavenumbers.iter().map(|x| x.to_bits()));
            result.extend(
                infrared
                    .bands
                    .intensities
                    .iter()
                    .flatten()
                    .map(|x| x.to_bits()),
            );
            result
        });
        if let Some(expected) = &expected {
            assert_eq!(expected, &got);
        } else {
            expected = Some(got);
        }
    }
}
