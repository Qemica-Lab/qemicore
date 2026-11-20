use super::*;
use qemicore_dft::{
    basis_eval,
    grid::{radial::RadialGrid, sphere::AngularGrid},
};
use qemicore_tensor::dual::Dual;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

struct AdmissionObserver {
    parent: Ctx,
    bytes: u64,
    entered: AtomicUsize,
    cancel: bool,
}

impl qemicore_common::ctx::ProgressSink for AdmissionObserver {
    fn emit(&self, event: &qemicore_common::ctx::Progress) {
        if matches!(event.detail, qemicore_common::ctx::Detail::Enter)
            && event.stage.ends_with("hirshfeld-i/ion/evaluate")
        {
            assert_eq!(self.parent.memory().used(), self.bytes);
            self.entered.fetch_add(1, Ordering::SeqCst);
            if self.cancel {
                self.parent.cancel_token().cancel();
            }
        }
    }
}

#[test]
fn prepared_ions_hold_exact_numerical_admission_before_provider_entry() {
    for electrons in 0..=2 {
        let plan = Plan::new(&Ctx::new(), 1, electrons, "6-31G").unwrap();
        let bytes = plan.bytes;
        let parent = Ctx::new().with_memory_limit(bytes);
        let observer = Arc::new(AdmissionObserver {
            parent: parent.clone(),
            bytes,
            entered: AtomicUsize::new(0),
            cancel: false,
        });
        let ctx = parent.clone().with_progress(observer.clone());
        let held = parent.reserve_memory(1).unwrap();
        assert_eq!(plan.run(&ctx).err().unwrap().code(), "MEM_EXCEEDED");
        assert_eq!(observer.entered.load(Ordering::SeqCst), 0);
        assert_eq!(parent.memory().used(), 1);
        drop(held);
        let plan = Plan::new(&ctx, 1, electrons, "6-31G").unwrap();
        assert_eq!(observer.entered.load(Ordering::SeqCst), 0);
        let reference = plan.run(&ctx).unwrap();
        assert_eq!(reference.metadata.electrons, electrons);
        assert_eq!(observer.entered.load(Ordering::SeqCst), 1);
        assert_eq!(parent.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            Plan::new(&Ctx::new(), 1, electrons, "6-31G")
                .unwrap()
                .run(&short)
                .err()
                .unwrap()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
    }
}

#[test]
fn prepared_ion_cancellation_and_numerical_failure_release_admission() {
    let plan = Plan::new(&Ctx::new(), 1, 1, "6-31G").unwrap();
    let bytes = plan.bytes;
    let parent = Ctx::new().with_memory_limit(bytes);
    let observer = Arc::new(AdmissionObserver {
        parent: parent.clone(),
        bytes,
        entered: AtomicUsize::new(0),
        cancel: true,
    });
    let ctx = parent.clone().with_progress(observer.clone());
    assert_eq!(plan.run(&ctx).err().unwrap().code(), "CANCELLED");
    assert_eq!(observer.entered.load(Ordering::SeqCst), 1);
    assert_eq!(parent.memory().used(), 0);
    assert_eq!(
        Plan::new(&ctx, 1, 1, "6-31G").unwrap_err().code(),
        "CANCELLED"
    );
    let impossible = Plan::new(&Ctx::new(), 1, 3, "STO-3G").unwrap();
    let failed = Ctx::new().with_memory_limit(impossible.bytes);
    assert!(impossible.run(&failed).is_err());
    assert_eq!(failed.memory().used(), 0);
}

#[test]
fn prepared_ion_replays_the_native_body_and_keeps_thread_bits() {
    for (z, electrons, name) in [
        (1, 0, "6-31G"),
        (1, 1, "6-31G"),
        (1, 2, "6-31G"),
        (8, 8, "6-31G"),
        (2, 2, "cc-pVDZ"),
    ] {
        let input = Plan::new(&Ctx::new(), z, electrons, name).unwrap();
        // Unadmitted original numerical body, without the prepared-plan wrapper.
        // This checks execution ownership, not an independent physical oracle.
        let expected = produce(&Ctx::new(), &input.mol, input.basis, z, electrons).unwrap();
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let input = Plan::new(&Ctx::new(), z, electrons, name).unwrap();
            let ctx = Ctx::new().with_memory_limit(input.bytes);
            let actual = pool.install(|| input.run(&ctx)).unwrap();
            assert_eq!(actual.metadata, expected.metadata);
            assert_eq!(actual.basis.shells, expected.basis.shells);
            assert_eq!(
                actual
                    .angular
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .angular
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            let mut values = [0.0; 4];
            let mut reference = [0.0; 4];
            actual
                .samples(&ctx, &[0.0, 0.25, 1.0, 4.0], &mut values)
                .unwrap();
            expected
                .samples(&ctx, &[0.0, 0.25, 1.0, 4.0], &mut reference)
                .unwrap();
            assert_eq!(values.map(f64::to_bits), reference.map(f64::to_bits));
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn ionic_quotes_use_actual_primitive_and_harmonic_storage_and_checked_arithmetic() {
    let ctx = Ctx::new();
    let make = |l, primitives, pure| {
        let mut shell = Shell::new(
            l,
            vec![0.5; primitives],
            &vec![1.0; primitives],
            Point::bohr(0.0, 0.0, 0.0),
            0,
        )
        .unwrap();
        shell.pure = pure;
        BasisSet {
            shells: vec![shell],
            name: "quote-test".into(),
        }
    };
    let small = make(0, 1, false);
    let contracted = make(0, 128, false);
    assert_eq!(small.n_functions(), contracted.n_functions());
    assert!(workspace_bytes(&ctx, &contracted).unwrap() > workspace_bytes(&ctx, &small).unwrap());
    // i shells make the storage difference exceed the quote's MiB rounding.
    let cart = make(6, 1, false);
    let pure = make(6, 1, true);
    assert!(workspace_bytes(&ctx, &cart).unwrap() > workspace_bytes(&ctx, &pure).unwrap());
    for basis in [&small, &contracted, &cart, &pure] {
        let n = u64::try_from(basis.n_functions()).unwrap();
        let raw = MdEngine::eri_dense_execution_bytes(&ctx, basis).unwrap()
            + MdEngine::core_one_electron_workspace_bytes(&ctx, basis, 1).unwrap()
            + 4096 * n * n
            + 1024 * n
            + (1 << 20);
        let expected = ((raw + (1 << 20) - 1) >> 20) << 20;
        assert_eq!(workspace_bytes(&ctx, basis).unwrap(), expected);
    }
    let mut bad = small;
    bad.shells[0].exponents[0] = f64::NAN;
    assert!(workspace_bytes(&ctx, &bad).is_err());
    assert!(numerical_bytes(usize::MAX, 0, 0).is_err());
    assert!(numerical_bytes(1, u64::MAX, 0).is_err());
    assert!(numerical_bytes(1, 0, u64::MAX).is_err());
}

#[test]
fn ionic_settings_preserve_the_reviewed_solver_branches() {
    let value = settings();
    assert_eq!(value.fock, qemicore_scf::driver::FockBuild::Dense);
    assert_eq!(value.diis_space, 8);
    assert!(matches!(value.guess, InitialGuess::Core));
    assert_eq!(value.convergence.to_bits(), 1e-10_f64.to_bits());
    assert_eq!(value.max_iterations, 256);
    assert_eq!(
        value.electric_field.map(f64::to_bits),
        [0.0_f64.to_bits(); 3]
    );
    assert!(!value.keep_integrals);
    assert_eq!(
        value.second_order.mode,
        qemicore_scf::soscf::SecondOrderMode::OnStall
    );
    assert_eq!(value.second_order.max_micro, 20);
    assert_eq!(
        value.stability.mode,
        qemicore_scf::stability::StabilityMode::Check
    );
    assert_eq!(value.stability.max_iterations, 60);
    assert!(
        value.stability.classes.real
            && value.stability.classes.complex
            && value.stability.classes.spin_flip
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "independent angular, radial and dual checks share the same deliberately anisotropic density"
)]
fn analytic_average_matches_independent_angular_quadrature_and_overlap() {
    let ctx = Ctx::new();
    let sphere = AngularGrid::for_degree(11);
    let mol = Molecule::new(
        vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        2,
    )
    .unwrap();
    for pure in [false, true] {
        let shells = (0..=4)
            .map(|l| {
                let mut shell = Shell::new(
                    l,
                    vec![0.7, 0.2],
                    &[0.8, 0.3],
                    Point::bohr(0.0, 0.0, 0.0),
                    0,
                )
                .unwrap();
                shell.pure = pure;
                shell
            })
            .collect();
        let basis = BasisSet {
            shells,
            name: "test-spdfg".into(),
        };
        let n = basis.n_functions();
        let coefficients: Vec<_> = (0..n)
            .map(|i| (f64::from(u32::try_from(i).unwrap()) + 0.7).sin())
            .collect();
        let mut density = Matrix::square(n);
        for i in 0..n {
            for j in 0..n {
                density.set(i, j, coefficients[i] * coefficients[j]);
            }
        }
        let reference = Reference {
            angular: average(&ctx, &basis, &density).unwrap(),
            basis: basis.clone(),
            metadata: IonicReference {
                z: 1,
                electrons: 1,
                multiplicity: 2,
                energy_hartree: 0.0,
                iterations: 0,
                residual: None,
                density_electrons: 1.0,
            },
        };
        let mut scratch = vec![0.0; basis.shells.len()];
        for radius in [0.0_f64, 0.3, 1.2, 3.0] {
            let points: Vec<_> = sphere
                .directions
                .iter()
                .map(|p| Point::bohr(radius * p.x, radius * p.y, radius * p.z))
                .collect();
            let values = basis_eval::evaluate(&ctx, &basis, &points, false).unwrap();
            let mut integral = 0.0;
            for (p, weight) in sphere.weights.iter().enumerate() {
                let orbital: f64 = coefficients
                    .iter()
                    .zip(values.row(p))
                    .map(|(c, v)| c * v)
                    .sum();
                integral += weight * orbital * orbital;
            }
            integral /= 4.0 * std::f64::consts::PI;
            let got = reference.sample(radius * radius, &mut scratch);
            assert!(
                (got - integral).abs() < 2e-12 * integral.abs().max(1.0),
                "pure={pure}, radius={radius}: {got} vs {integral}"
            );
        }
        let radial = RadialGrid::mura_knowles(180, 1);
        let integrated: f64 = radial
            .radii
            .iter()
            .zip(&radial.weights)
            .map(|(r, w)| 4.0 * std::f64::consts::PI * w * reference.sample(r * r, &mut scratch))
            .sum();
        let overlap = MdEngine::new()
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let mut count = 0.0;
        for i in 0..n {
            for j in 0..n {
                count += density.get(i, j) * overlap.get(j, i);
            }
        }
        assert!(
            (integrated - count).abs() < 2e-9 * count.abs().max(1.0),
            "{integrated} vs {count}"
        );
        let dual = reference.sample(
            Dual::variable(0.8),
            &mut vec![Dual::constant(0.0); basis.shells.len()],
        );
        let h = 1e-5;
        let finite = (reference.sample(0.8 + h, &mut scratch)
            - reference.sample(0.8 - h, &mut scratch))
            / (2.0 * h);
        assert!((dual.derivative - finite).abs() < 2e-8);
    }
}

#[test]
fn native_integer_ions_preserve_population_and_explicit_spin_convention() {
    let ctx = Ctx::new();
    for (z, electrons, spin) in [
        (1, 0, 1),
        (1, 1, 2),
        (1, 2, 1),
        (8, 7, 4),
        (8, 8, 3),
        (8, 9, 2),
    ] {
        let reference = build(&ctx, z, electrons, "6-31G").unwrap();
        assert_eq!(reference.metadata.multiplicity, spin);
        assert!((reference.metadata.density_electrons - f64::from(electrons)).abs() < 1e-7);
        let radial = RadialGrid::mura_knowles(180, z);
        let squared: Vec<_> = radial.radii.iter().map(|r| r * r).collect();
        let mut samples = vec![0.0; squared.len()];
        reference.samples(&ctx, &squared, &mut samples).unwrap();
        let integrated: f64 = samples
            .iter()
            .zip(&radial.weights)
            .map(|(p, w)| 4.0 * std::f64::consts::PI * p * w)
            .sum();
        assert!(
            (integrated - f64::from(electrons)).abs() < 1e-7,
            "Z={z}, N={electrons}: {integrated}"
        );
        assert_eq!(reference.metadata.residual.is_some(), electrons != 0);
    }
}

#[test]
fn reference_domain_memory_and_cancellation_are_explicit() {
    assert!(multiplicity(37).is_err());
    // 4s2 3dn high spin, then 4p: Sc, Fe, Cu, Zn, Ga, Br, Kr.
    for (electrons, want) in [
        (21, 2),
        (26, 5),
        (29, 2),
        (30, 1),
        (31, 2),
        (35, 2),
        (36, 1),
    ] {
        assert_eq!(multiplicity(electrons).unwrap(), want, "N = {electrons}");
    }
    let ctx = Ctx::new();
    let plan = Plan::new(&ctx, 1, 1, "6-31G").unwrap();
    let mut malformed = plan.basis.clone();
    malformed.shells.clear();
    assert!(workspace_bytes(&ctx, &malformed).is_err());
    malformed.shells = vec![plan.basis.shells[0].clone(); 129];
    assert!(workspace_bytes(&ctx, &malformed).is_err());
    let bytes = plan.bytes;
    assert!(build(&Ctx::new().with_memory_limit(bytes - 1), 1, 1, "6-31G").is_err());
    let reference = build(&Ctx::new().with_memory_limit(bytes), 1, 1, "6-31G").unwrap();
    assert!(reference.samples(&Ctx::new(), &[-1.0], &mut [0.0]).is_err());
    assert!(
        reference
            .samples(&Ctx::new(), &[f64::NAN], &mut [0.0])
            .is_err()
    );
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(build(&ctx, 1, 1, "6-31G").is_err());
    assert!(reference.samples(&ctx, &[1.0], &mut [0.0]).is_err());
}
