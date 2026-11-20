//! Native property consumers of implicit moving-metric RHF/UHF/ROHF response.
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::dipole::dipole;
use qemicore_scf::cphf::directional::molecular;
use qemicore_workflow::molecular_response::{Reference, Response, UnrestrictedReference};

#[path = "molecular_response/restricted_open.rs"]
mod restricted_open;

#[path = "molecular_response/ks.rs"]
mod ks;

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4309, -0.8867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}
fn ion() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[test]
fn water_and_ion_dipole_derivatives_match_independently_reconverged_geometries() {
    let ctx = Ctx::new();
    for mol in [water(), ion()] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let d = &[[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]][..mol.len()];
        let got = reference.dipole(d).unwrap();
        let base = dipole(&ctx, &MdEngine, &mol, &basis, &reference.state().density).unwrap();
        for k in 0..3 {
            assert!((got.dipole.dipole.au[k] - base.au[k]).abs() < 2e-11);
        }
        // Predeclared 2e-6 absolute relaxed dipole-derivative tolerance at two steps.
        for step in [1e-4, 5e-5] {
            let displaced = |h: f64| {
                let mut m = mol.clone();
                for (atom, seed) in m.atoms.iter_mut().zip(d) {
                    let r = atom.position;
                    atom.position =
                        Point::bohr(r.x + h * seed[0], r.y + h * seed[1], r.z + h * seed[2]);
                }
                let b = BasisSet::build("STO-3G", &m).unwrap();
                let r = molecular::Reference::new(&ctx, &m, &b).unwrap();
                dipole(&ctx, &MdEngine, &m, &b, &r.state().density).unwrap()
            };
            let (plus, minus) = (displaced(step), displaced(-step));
            for k in 0..3 {
                let fd = (plus.au[k] - minus.au[k]) / (2. * step);
                let fixed =
                    fd + f64::from(mol.charge) * (plus.origin[k] - minus.origin[k]) / (2. * step);
                assert!((got.dipole.moving_origin_derivative[k] - fd).abs() < 2e-6);
                assert!((got.dipole.fixed_origin_derivative[k] - fixed).abs() < 2e-6);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn physical_translation_rotation_and_direction_linearity_hold_for_neutral_and_ion() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for mol in [water(), ion()] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = Reference::new(&ctx, &mol, &basis).unwrap();
        let t = [0.2, -0.3, 0.4];
        let translated = reference.dipole(&vec![t; mol.len()]).unwrap();
        for (k, &t) in t.iter().enumerate() {
            assert!(
                (translated.dipole.fixed_origin_derivative[k] - f64::from(mol.charge) * t).abs()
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
        let rotated = reference.dipole(&rotation).unwrap();
        let expected = cross(omega, rotated.dipole.dipole.au);
        let expected_fixed = cross(omega, rotated.dipole.fixed_origin_au);
        for k in 0..3 {
            assert!((rotated.dipole.moving_origin_derivative[k] - expected[k]).abs() < 2e-8);
            assert!((rotated.dipole.fixed_origin_derivative[k] - expected_fixed[k]).abs() < 2e-8);
        }
        let direction = &[[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]][..mol.len()];
        let got = reference.dipole(direction).unwrap();
        let scaled = reference
            .dipole(
                &direction
                    .iter()
                    .map(|d| d.map(|v| -1.7 * v))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let zero = reference.dipole(&vec![[0.; 3]; mol.len()]).unwrap();
        for k in 0..3 {
            assert!(
                (scaled.dipole.fixed_origin_derivative[k]
                    + 1.7 * got.dipole.fixed_origin_derivative[k])
                    .abs()
                    < 2e-9
            );
            assert!(zero.dipole.fixed_origin_derivative[k].abs() < 2e-12);
        }
        assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
    }
    assert_eq!(ctx.memory().used(), 0);
}

fn bits(r: &Response) -> Vec<u64> {
    [
        r.dipole.dipole.au,
        r.dipole.dipole.origin,
        r.dipole.fixed_origin_au,
        r.dipole.fixed_origin_derivative,
        r.dipole.moving_origin_derivative,
        r.dipole.origin_derivative,
    ]
    .into_iter()
    .flatten()
    .chain([r.energy_derivative, r.residual])
    .map(f64::to_bits)
    .collect()
}

#[test]
fn reusable_reference_thread_determinism_admission_and_failure_cleanup() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mol = ion();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let expected = reference.dipole(&d).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| {
            let r = Reference::new(&ctx, &mol, &basis).unwrap();
            r.dipole(&d).unwrap()
        });
        assert_eq!(got.iterations, expected.iterations);
        assert_eq!(bits(&got), bits(&expected));
    }
    assert!(reference.dipole(&[]).is_err());
    assert!(reference.dipole(&[[f64::NAN; 3]; 2]).is_err());
    assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
    ctx.cancel_token().cancel();
    assert_eq!(reference.dipole(&d).unwrap_err().code(), "CANCELLED");
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
    // Construction fits exactly; a direction needs additional native assembly scratch.
    let limited = Ctx::new()
        .with_memory_limit(molecular::REFERENCE_BYTES + molecular::REFERENCE_SCRATCH_BYTES);
    let reference = Reference::new(&limited, &mol, &basis).unwrap();
    assert_eq!(reference.dipole(&d).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(limited.memory().used(), molecular::REFERENCE_BYTES);
    drop(reference);
    assert_eq!(limited.memory().used(), 0);
}

fn radical() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(2.1, 0.4, 2.2)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap()
}

#[test]
fn unrestricted_dipoles_match_two_step_reconvergence_in_both_origin_conventions() {
    let ctx = Ctx::new();
    let mut cation = water();
    cation.charge = 1;
    cation.multiplicity = 2;
    let hydrogen = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.1)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    for mol in [radical(), cation, hydrogen] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = UnrestrictedReference::new(&ctx, &mol, &basis).unwrap();
        let direction = &[[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]][..mol.len()];
        let got = reference.dipole(direction).unwrap();
        let density = reference
            .state()
            .alpha
            .density
            .axpy(1., &reference.state().beta.density)
            .unwrap();
        let value = dipole(&ctx, &MdEngine, &mol, &basis, &density).unwrap();
        for k in 0..3 {
            assert!((got.dipole.dipole.au[k] - value.au[k]).abs() < 2e-11);
        }
        // Same predeclared 2e-6 dipole and 2e-7 energy gates as native response.
        for step in [1e-4, 5e-5] {
            let displaced = |h: f64| {
                let mut m = mol.clone();
                for (a, d) in m.atoms.iter_mut().zip(direction) {
                    let r = a.position;
                    a.position = Point::bohr(r.x + h * d[0], r.y + h * d[1], r.z + h * d[2]);
                }
                let b = BasisSet::build("STO-3G", &m).unwrap();
                let r = qemicore_scf::cphf::directional::unrestricted::molecular::Reference::new(
                    &ctx, &m, &b,
                )
                .unwrap();
                let p = r
                    .state()
                    .alpha
                    .density
                    .axpy(1., &r.state().beta.density)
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
        assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_translation_rotation_linearity_and_closed_shell_reduction() {
    let ctx = Ctx::new();
    for mol in [radical(), water()] {
        let b = BasisSet::build("STO-3G", &mol).unwrap();
        let r = UnrestrictedReference::new(&ctx, &mol, &b).unwrap();
        let t = [0.2, -0.3, 0.4];
        let translated = r.dipole(&vec![t; mol.len()]).unwrap();
        for (k, t) in t.into_iter().enumerate() {
            assert!(
                (translated.dipole.fixed_origin_derivative[k] - f64::from(mol.charge) * t).abs()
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
        let d = &[[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]][..mol.len()];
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
            let rhf = Reference::new(&ctx, &mol, &b).unwrap().dipole(d).unwrap();
            for k in 0..3 {
                assert!(
                    (got.dipole.fixed_origin_derivative[k] - rhf.dipole.fixed_origin_derivative[k])
                        .abs()
                        < 2e-9
                );
            }
            assert!((got.energy_derivative - rhf.energy_derivative).abs() < 2e-9);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn unrestricted_rebuilt_reference_thread_bits_and_exact_short_admission() {
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let d = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];
    let peak = molecular::REFERENCE_BYTES
        + qemicore_ints::autodiff::response::OUTPUT_BYTES
        + qemicore_ints::autodiff::response::WORKSPACE_BYTES;
    let ctx = Ctx::new().with_memory_limit(peak);
    let expected = {
        let r = UnrestrictedReference::new(&ctx, &mol, &basis).unwrap();
        let got = r.dipole(&d).unwrap();
        assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
        assert!(r.dipole(&[]).is_err());
        assert!(r.dipole(&[[f64::NAN; 3]; 2]).is_err());
        assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
        got
    };
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| {
            UnrestrictedReference::new(&ctx, &mol, &basis)
                .unwrap()
                .dipole(&d)
                .unwrap()
        });
        assert_eq!(bits(&got), bits(&expected));
        assert_eq!(got.iterations, expected.iterations);
        assert_eq!(ctx.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(peak - 1);
    let r = UnrestrictedReference::new(&short, &mol, &basis).unwrap();
    assert_eq!(r.dipole(&d).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), molecular::REFERENCE_BYTES);
    drop(r);
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn unrestricted_property_stage_cancellation_releases_response_without_extra_scf() {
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
        fn emit(&self, progress: &Progress) {
            if matches!(progress.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::Relaxed);
            }
            if self.cancel
                && matches!(progress.detail, Detail::Enter)
                && progress.stage.ends_with("molecular-uhf-dipole")
            {
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let mol = radical();
    let b = BasisSet::build("STO-3G", &mol).unwrap();
    for cancel in [false, true] {
        let base = Ctx::new();
        let sink = Arc::new(Sink {
            watcher: base.clone(),
            iterations: AtomicUsize::new(0),
            cancel,
        });
        let ctx = base.with_progress(sink.clone());
        let r = UnrestrictedReference::new(&ctx, &mol, &b).unwrap();
        let count = sink.iterations.load(Ordering::Relaxed);
        assert!(count > 0);
        let result = r.dipole(&[[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]]);
        if cancel {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        } else {
            result.unwrap();
            r.dipole(&[[0.2, 0.1, -0.3]; 2]).unwrap();
        }
        assert_eq!(sink.iterations.load(Ordering::Relaxed), count);
        assert_eq!(ctx.memory().used(), molecular::REFERENCE_BYTES);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}
