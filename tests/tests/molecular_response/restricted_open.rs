use super::*;
use qemicore_scf::{cphf::directional::restricted_open::molecular as native, rohf::Convention};
use qemicore_workflow::molecular_response::RestrictedOpenReference;

const CONVENTIONS: [Convention; 2] = [Convention::Roothaan, Convention::Davidson];
const DIRECTION: [[f64; 3]; 3] = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]];

#[test]
fn both_conventions_match_two_step_reconvergence_in_both_origin_conventions() {
    let ctx = Ctx::new();
    let mut cation = water();
    cation.charge = 1;
    cation.multiplicity = 2;
    for mol in [radical(), cation] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let direction = &DIRECTION[..mol.len()];
        let mut answers = Vec::new();
        for convention in CONVENTIONS {
            let reference = RestrictedOpenReference::new(&ctx, &mol, &basis, convention).unwrap();
            assert_eq!(reference.convention(), convention);
            let got = reference.dipole(direction).unwrap();
            let density = reference
                .state()
                .density_alpha
                .axpy(1., &reference.state().density_beta)
                .unwrap();
            let value = dipole(&ctx, &MdEngine, &mol, &basis, &density).unwrap();
            for k in 0..3 {
                assert!((got.dipole.dipole.au[k] - value.au[k]).abs() < 2e-11);
            }
            // Predeclared gates: dipole derivatives 2e-6 and energy 2e-7, both steps.
            for step in [1e-4, 5e-5] {
                let displaced = |h: f64| {
                    let mut m = mol.clone();
                    for (a, d) in m.atoms.iter_mut().zip(direction) {
                        let r = a.position;
                        a.position = Point::bohr(r.x + h * d[0], r.y + h * d[1], r.z + h * d[2]);
                    }
                    let b = BasisSet::build("STO-3G", &m).unwrap();
                    let r = native::Reference::new(&ctx, &m, &b, convention).unwrap();
                    let p = r
                        .state()
                        .density_alpha
                        .axpy(1., &r.state().density_beta)
                        .unwrap();
                    (
                        dipole(&ctx, &MdEngine, &m, &b, &p).unwrap(),
                        r.state().energy_total,
                    )
                };
                let ((plus, ep), (minus, em)) = (displaced(step), displaced(-step));
                assert!((got.energy_derivative - (ep - em) / (2. * step)).abs() < 2e-7);
                for k in 0..3 {
                    let moving = (plus.au[k] - minus.au[k]) / (2. * step);
                    let fixed = moving
                        + f64::from(mol.charge) * (plus.origin[k] - minus.origin[k]) / (2. * step);
                    assert!((got.dipole.moving_origin_derivative[k] - moving).abs() < 2e-6);
                    assert!((got.dipole.fixed_origin_derivative[k] - fixed).abs() < 2e-6);
                }
            }
            assert_eq!(ctx.memory().used(), native::REFERENCE_BYTES);
            answers.push(got);
        }
        for k in 0..3 {
            assert!(
                (answers[0].dipole.moving_origin_derivative[k]
                    - answers[1].dipole.moving_origin_derivative[k])
                    .abs()
                    < 2e-7
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn translation_rotation_linearity_and_closed_shell_reduction() {
    let ctx = Ctx::new();
    for mol in [radical(), water()] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for convention in CONVENTIONS {
            let r = RestrictedOpenReference::new(&ctx, &mol, &basis, convention).unwrap();
            let t = [0.2, -0.3, 0.4];
            let translated = r.dipole(&vec![t; mol.len()]).unwrap();
            for (k, t) in t.into_iter().enumerate() {
                assert!(
                    (translated.dipole.fixed_origin_derivative[k] - f64::from(mol.charge) * t)
                        .abs()
                        < 2e-9
                );
                assert!(translated.dipole.moving_origin_derivative[k].abs() < 2e-9);
            }
            let omega = [0.2, -0.1, 0.3];
            let rotation: Vec<_> = mol
                .atoms
                .iter()
                .map(|a| cross(omega, [a.position.x, a.position.y, a.position.z]))
                .collect();
            let rotated = r.dipole(&rotation).unwrap();
            let expected = cross(omega, rotated.dipole.dipole.au);
            let fixed = cross(omega, rotated.dipole.fixed_origin_au);
            for k in 0..3 {
                assert!((rotated.dipole.moving_origin_derivative[k] - expected[k]).abs() < 2e-8);
                assert!((rotated.dipole.fixed_origin_derivative[k] - fixed[k]).abs() < 2e-8);
            }
            let d = &DIRECTION[..mol.len()];
            let got = r.dipole(d).unwrap();
            let scaled = r
                .dipole(&d.iter().map(|d| d.map(|x| -1.7 * x)).collect::<Vec<_>>())
                .unwrap();
            let zero = r.dipole(&vec![[0.; 3]; mol.len()]).unwrap();
            for k in 0..3 {
                assert!(
                    (scaled.dipole.fixed_origin_derivative[k]
                        + 1.7 * got.dipole.fixed_origin_derivative[k])
                        .abs()
                        < 2e-9
                );
                assert!(zero.dipole.fixed_origin_derivative[k].abs() < 2e-12);
            }
            if mol.multiplicity == 1 {
                let rhf = Reference::new(&ctx, &mol, &basis)
                    .unwrap()
                    .dipole(d)
                    .unwrap();
                for k in 0..3 {
                    assert!(
                        (got.dipole.fixed_origin_derivative[k]
                            - rhf.dipole.fixed_origin_derivative[k])
                            .abs()
                            < 2e-9
                    );
                }
                assert!((got.energy_derivative - rhf.energy_derivative).abs() < 2e-9);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rebuilt_reference_thread_bits_and_exact_short_admission() {
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let direction = &DIRECTION[..mol.len()];
    let peak = native::REFERENCE_BYTES
        + qemicore_ints::autodiff::response::OUTPUT_BYTES
        + qemicore_ints::autodiff::response::WORKSPACE_BYTES;
    for convention in CONVENTIONS {
        let ctx = Ctx::new().with_memory_limit(peak);
        let expected = {
            let r = RestrictedOpenReference::new(&ctx, &mol, &basis, convention).unwrap();
            let got = r.dipole(direction).unwrap();
            assert_eq!(ctx.memory().used(), native::REFERENCE_BYTES);
            assert!(r.dipole(&[]).is_err());
            assert!(r.dipole(&[[f64::NAN; 3]; 2]).is_err());
            assert_eq!(ctx.memory().used(), native::REFERENCE_BYTES);
            got
        };
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| {
                RestrictedOpenReference::new(&ctx, &mol, &basis, convention)
                    .unwrap()
                    .dipole(direction)
                    .unwrap()
            });
            assert_eq!(bits(&got), bits(&expected));
            assert_eq!(got.iterations, expected.iterations);
            assert_eq!(ctx.memory().used(), 0);
        }
        let short = Ctx::new().with_memory_limit(peak - 1);
        let r = RestrictedOpenReference::new(&short, &mol, &basis, convention).unwrap();
        assert_eq!(r.dipole(direction).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), native::REFERENCE_BYTES);
        drop(r);
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn property_stage_cancellation_releases_response_without_extra_scf() {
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
                && p.stage.ends_with("molecular-rohf-dipole")
            {
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for cancel in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            iterations: AtomicUsize::new(0),
            cancel,
        });
        let ctx = base.with_progress(sink.clone());
        let r = RestrictedOpenReference::new(&ctx, &mol, &basis, Convention::Roothaan).unwrap();
        let count = sink.iterations.load(Ordering::Relaxed);
        assert!(count > 0);
        let result = r.dipole(&DIRECTION[..mol.len()]);
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            result.unwrap();
            r.dipole(&[[0.1; 3]; 2]).unwrap();
        }
        assert_eq!(sink.iterations.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), native::REFERENCE_BYTES);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}
