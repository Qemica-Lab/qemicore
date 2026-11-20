//! Independent value-SCF checks for the native molecular KS dipole consumer.
use super::*;
use qemicore_dft::{
    contribution::XcContribution,
    functional::{Functional, lda::Svwn, mixture::Mixture, pbe::Pbe0},
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::workspace::Reservation;
use qemicore_workflow::molecular_response::KohnShamReference;

#[path = "ks/hessian.rs"]
mod hessian;

fn settings() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: false,
    }
}
fn functional(index: usize) -> Box<dyn Functional> {
    match index {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe0),
        _ => Box::new(
            Mixture::new(
                "same-label",
                0.23,
                &[
                    (if index == 2 { 0.37 } else { 0.73 }, "slater"),
                    (0.4, "pbe-c"),
                ],
            )
            .unwrap(),
        ),
    }
}
fn molecule(open: bool) -> Molecule {
    Molecule::new(
        vec![
            Atom::new(if open { "Li" } else { "He" }, Point::bohr(-0.6, 0.1, -0.2)).unwrap(),
            Atom::new("H", Point::bohr(1.7, -0.2, 0.3)).unwrap(),
        ],
        1,
        if open { 2 } else { 1 },
    )
    .unwrap()
}
fn reference<'a>(
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    index: usize,
    spin: Spin,
) -> KohnShamReference<'a> {
    KohnShamReference::new(
        ctx,
        mol,
        basis,
        functional(index),
        MolecularGrid::build(ctx, mol, settings()).unwrap(),
        spin,
    )
    .unwrap()
}
fn seeds() -> [[f64; 3]; 2] {
    [[0.13, -0.21, 0.07], [-0.1, 0.04, 0.31]]
}

#[test]
fn rks_uks_dipoles_match_ordinary_reconverged_scf_at_both_steps() {
    let ctx = Ctx::new();
    for open in [false, true] {
        let mol = molecule(open);
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let spin = if open {
            Spin::Unrestricted
        } else {
            Spin::Restricted
        };
        let mut custom = Vec::new();
        for index in 0..4 {
            let r = reference(&ctx, &mol, &basis, index, spin);
            let initial_iterations = r.state().iterations();
            let before = ctx.memory().used();
            let got = r.dipole(&seeds()).unwrap();
            assert!(got.residual <= qemicore_scf::cpks::TOLERANCE);
            assert_eq!(ctx.memory().used(), before);
            if index >= 2 {
                custom.push(got.dipole.dipole.au);
            }
            // Predeclared gates: 2e-6 dipole derivative, 1e-6 energy at BOTH steps.
            for h in [1e-4, 5e-5] {
                let displaced = |step: f64| {
                    let mut m = mol.clone();
                    for (atom, d) in m.atoms.iter_mut().zip(seeds()) {
                        atom.position.x += step * d[0];
                        atom.position.y += step * d[1];
                        atom.position.z += step * d[2];
                    }
                    let b = BasisSet::build("STO-3G", &m).unwrap();
                    let xc =
                        XcContribution::new(&ctx, &m, &b, functional(index), settings()).unwrap();
                    let mut controls = ScfSettings {
                        convergence: 1e-11,
                        max_iterations: 200,
                        ..ScfSettings::default()
                    };
                    controls.stability.mode = qemicore_scf::stability::StabilityMode::Off;
                    let (p, energy) = if open {
                        let s = uhf::run_with(&ctx, &m, &b, &MdEngine::new(), controls, Some(&xc))
                            .unwrap();
                        (
                            s.alpha.density.axpy(1., &s.beta.density).unwrap(),
                            s.energy_total,
                        )
                    } else {
                        let s = rhf::run_with(&ctx, &m, &b, &MdEngine::new(), controls, Some(&xc))
                            .unwrap();
                        (s.density, s.energy_total)
                    };
                    (dipole(&ctx, &MdEngine, &m, &b, &p).unwrap(), energy)
                };
                let ((plus, ep), (minus, em)) = (displaced(h), displaced(-h));
                assert!((got.energy_derivative - (ep - em) / (2. * h)).abs() < 1e-6);
                for k in 0..3 {
                    let moving = (plus.au[k] - minus.au[k]) / (2. * h);
                    let fixed = moving
                        + f64::from(mol.charge) * (plus.origin[k] - minus.origin[k]) / (2. * h);
                    assert!(
                        (got.dipole.moving_origin_derivative[k] - moving).abs() < 2e-6,
                        "open={open} functional={index} h={h} axis={k}"
                    );
                    assert!((got.dipole.fixed_origin_derivative[k] - fixed).abs() < 2e-6);
                }
            }
            assert_eq!(initial_iterations, r.state().iterations());
        }
        assert!(
            custom[0]
                .iter()
                .zip(custom[1])
                .any(|(a, b)| (a - b).abs() > 1e-5)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ks_spin_reduction_translation_linearity_and_thread_bits() {
    let ctx = Ctx::new();
    let mol = molecule(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let rks = reference(&ctx, &mol, &basis, 1, Spin::Restricted);
    let uks = reference(&ctx, &mol, &basis, 1, Spin::Unrestricted);
    let got = rks.dipole(&seeds()).unwrap();
    let other = uks.dipole(&seeds()).unwrap();
    for k in 0..3 {
        assert!(
            (got.dipole.fixed_origin_derivative[k] - other.dipole.fixed_origin_derivative[k]).abs()
                < 2e-8
        );
    }
    let t = [0.2, -0.3, 0.4];
    let translation = rks.dipole(&[t; 2]).unwrap();
    let scaled = rks.dipole(&seeds().map(|d| d.map(|v| -0.4 * v))).unwrap();
    for (k, t) in t.into_iter().enumerate() {
        assert!((translation.dipole.fixed_origin_derivative[k] - t).abs() < 2e-9);
        assert!(translation.dipole.moving_origin_derivative[k].abs() < 2e-9);
        assert!(
            (scaled.dipole.fixed_origin_derivative[k]
                + 0.4 * got.dipole.fixed_origin_derivative[k])
                .abs()
                < 2e-9
        );
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let repeated = pool.install(|| {
            reference(&ctx, &mol, &basis, 1, Spin::Restricted)
                .dipole(&seeds())
                .unwrap()
        });
        assert_eq!(bits(&got), bits(&repeated));
        assert_eq!(got.iterations, repeated.iterations);
    }
}

#[test]
fn ks_dipole_exact_short_admission_and_cancellation_release_storage() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let mol = molecule(true);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let r = reference(&ctx, &mol, &basis, 1, Spin::Unrestricted);
    let before = ctx.memory().used();
    let peak = r.workspace_bytes().unwrap();
    for shortage in [1, 0] {
        let hold = Reservation::new(&ctx, (128 << 20) - before - peak + shortage).unwrap();
        let result = r.dipole(&seeds());
        if shortage == 1 {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            result.unwrap();
        }
        drop(hold);
        assert_eq!(ctx.memory().used(), before);
    }
    assert!(r.dipole(&[]).is_err());
    assert!(r.dipole(&[[f64::NAN; 3]; 2]).is_err());
    assert_eq!(ctx.memory().used(), before);
    ctx.cancel_token().cancel();
    assert_eq!(r.dipole(&seeds()).unwrap_err().code(), "CANCELLED");
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn ks_property_stage_cancellation_and_reuse_do_not_add_scf_iterations() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        watcher: Ctx,
        iterations: AtomicUsize,
        cancel: bool,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::Relaxed);
            }
            if self.cancel
                && matches!(p.detail, Detail::Enter)
                && p.stage.ends_with("molecular-ks-dipole")
            {
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let mol = molecule(true);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for cancel in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            iterations: AtomicUsize::new(0),
            cancel,
        });
        let ctx = base.with_progress(sink.clone());
        let r = reference(&ctx, &mol, &basis, 1, Spin::Unrestricted);
        let count = sink.iterations.load(Ordering::Relaxed);
        let before = ctx.memory().used();
        assert!(count > 0);
        let result = r.dipole(&seeds());
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            result.unwrap();
            r.dipole(&[[0.1; 3]; 2]).unwrap();
        }
        assert_eq!(sink.iterations.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), before);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ks_empty_beta_hf_limit_and_open_shell_thread_bits() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(-0.5, 0.1, 0.2)).unwrap(),
            Atom::new("H", Point::bohr(1.2, -0.2, 0.3)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ks = KohnShamReference::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Mixture::new("hf", 1., &[]).unwrap()),
        MolecularGrid::build(&ctx, &mol, settings()).unwrap(),
        Spin::Unrestricted,
    )
    .unwrap();
    assert_eq!(ks.state().channels()[1].n_occupied, 0);
    let got = ks.dipole(&seeds()).unwrap();
    let hf = UnrestrictedReference::new(&ctx, &mol, &basis)
        .unwrap()
        .dipole(&seeds())
        .unwrap();
    for k in 0..3 {
        assert!(
            (got.dipole.fixed_origin_derivative[k] - hf.dipole.fixed_origin_derivative[k]).abs()
                < 2e-9
        );
        assert!((got.dipole.dipole.au[k] - hf.dipole.dipole.au[k]).abs() < 2e-9);
    }
    let radical = molecule(true);
    let b = BasisSet::build("STO-3G", &radical).unwrap();
    let expected = reference(&ctx, &radical, &b, 1, Spin::Unrestricted)
        .dipole(&seeds())
        .unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| {
            reference(&ctx, &radical, &b, 1, Spin::Unrestricted)
                .dipole(&seeds())
                .unwrap()
        });
        assert_eq!(bits(&expected), bits(&got));
        assert_eq!(expected.iterations, got.iterations);
    }
}
