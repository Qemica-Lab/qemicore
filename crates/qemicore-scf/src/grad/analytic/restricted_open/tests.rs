use super::*;
use crate::{
    ScfSettings,
    rohf::{self, Convention},
    stability::StabilityMode,
};
use qemicore_basis::Shell;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_mol::{Atom, Point};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn controls() -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        // Custom shell lists have no named atomic SAD reference. The native
        // core guess consumes the actual basis at every displaced geometry.
        guess: crate::guess::InitialGuess::Core,
        stability: crate::stability::StabilitySettings {
            mode: StabilityMode::Off,
            ..Default::default()
        },
        ..Default::default()
    }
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

fn state(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, convention: Convention) -> RohfResult {
    rohf::run_with(ctx, mol, basis, &MdEngine, controls(), convention).unwrap()
}

fn displaced(
    mol: &Molecule,
    basis: &BasisSet,
    direction: &[[f64; 3]],
    step: f64,
) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (a, d) in mol.atoms.iter_mut().zip(direction) {
        a.position = Point::bohr(
            a.position.x + step * d[0],
            a.position.y + step * d[1],
            a.position.z + step * d[2],
        );
    }
    let mut basis = basis.clone();
    for shell in &mut basis.shells {
        shell.center = mol.atoms[shell.atom].position;
    }
    (mol, basis)
}

fn near(a: &[[f64; 3]], b: &[[f64; 3]], gate: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!((a - b).abs() < gate, "{a} vs {b}, gate {gate}");
    }
}

fn difference(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    direction: &[[f64; 3]],
    convention: Convention,
    step: f64,
) -> f64 {
    let energy = |step| {
        let (m, b) = displaced(mol, basis, direction, step);
        state(ctx, &m, &b, convention).energy_total
    };
    (energy(step) - energy(-step)) / (2. * step)
}

#[test]
fn shared_gradients_match_two_reconverged_energy_steps_in_both_conventions() {
    let water = qemicore_mol::io::parse(
        "3\n\nO 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6",
        qemicore_mol::io::Format::Xyz,
        1,
        2,
    )
    .unwrap();
    let ctx = Ctx::new();
    for mol in [radical(), water] {
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        for convention in [Convention::Roothaan, Convention::Davidson] {
            let reference = state(&ctx, &mol, &basis, convention);
            let result = gradient(&ctx, &mol, &basis, &reference).unwrap();
            // Predeclared gates: 2e-6 Ha/Bohr at BOTH original steps, not
            // agreement with the better of two differences.
            for coordinate in 0..3 * mol.len() {
                let mut d = vec![[0.; 3]; mol.len()];
                d[coordinate / 3][coordinate % 3] = 1.;
                for step in [2e-4, 1e-4] {
                    let fd = difference(&ctx, &mol, &basis, &d, convention, step);
                    assert!(
                        (result.components[coordinate / 3][coordinate % 3] - fd).abs() < 2e-6,
                        "{convention:?}, coordinate {coordinate}, step {step}: {} vs {fd}",
                        result.components[coordinate / 3][coordinate % 3]
                    );
                }
            }
            for axis in 0..3 {
                assert!(result.components.iter().map(|g| g[axis]).sum::<f64>().abs() < 2e-9);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn contracted_cartesian_and_pure_f_shells_extend_beyond_the_ad_domain() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.7, 0.5, -0.4)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let direction = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1]];
    for pure in [false, true] {
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        let mut f = Shell::new(3, vec![0.7, 0.3], &[0.8, 0.2], mol.atoms[0].position, 0).unwrap();
        f.pure = pure;
        basis.shells.push(f);
        assert!(qemicore_ints::autodiff::validate(&mol, &basis).is_err());
        let reference = state(&ctx, &mol, &basis, Convention::Roothaan);
        let result = gradient(&ctx, &mol, &basis, &reference).unwrap();
        let analytic: f64 = result
            .components
            .iter()
            .flatten()
            .zip(direction.iter().flatten())
            .map(|(g, d)| g * d)
            .sum();
        for step in [2e-4, 1e-4] {
            let fd = difference(&ctx, &mol, &basis, &direction, Convention::Roothaan, step);
            assert!(
                (analytic - fd).abs() < 2e-6,
                "pure {pure}: {analytic} vs {fd}"
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn closed_and_polarized_limits_and_effective_energy_independence() {
    let ctx = Ctx::new();
    for (charge, mult) in [(0, 1), (1, 2), (0, 3)] {
        let mol = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.1, 0., 0.2)).unwrap(),
                Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
            ],
            charge,
            mult,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let mut reference = state(&ctx, &mol, &basis, Convention::Roothaan);
        let a = gradient(&ctx, &mol, &basis, &reference).unwrap();
        let u = crate::uhf::run(&ctx, &mol, &basis, &MdEngine, controls()).unwrap();
        let b = super::super::gradient_unrestricted(&ctx, &mol, &basis, &u).unwrap();
        near(&a.components, &b, 2e-8);
        reference.orbital_energies.fill(1234.);
        let altered = gradient(&ctx, &mol, &basis, &reference).unwrap();
        assert_eq!(a.components, altered.components);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn shared_occupied_gauges_and_cartesian_covariance_preserve_gradients() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(
        "3\n\nO 0 0 0\nH 0.758 0 0.586\nH -0.7 0.1 0.6",
        qemicore_mol::io::Format::Xyz,
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut reference = state(&ctx, &mol, &basis, Convention::Roothaan);
    let a = gradient(&ctx, &mol, &basis, &reference).unwrap();
    for (i, j) in [(0, 1), (5, 6)] {
        for row in 0..reference.coefficients.rows() {
            let x = reference.coefficients.get(row, i);
            let y = reference.coefficients.get(row, j);
            reference.coefficients.set(row, i, 0.8 * x + 0.6 * y);
            reference.coefficients.set(row, j, -0.6 * x + 0.8 * y);
        }
    }
    let gauge = gradient(&ctx, &mol, &basis, &reference).unwrap();
    near(&a.components, &gauge.components, 2e-9);
    let mut moved = mol.clone();
    for a in &mut moved.atoms {
        a.position = Point::bohr(-a.position.y + 0.7, a.position.x - 0.3, a.position.z + 0.2);
    }
    let moved_basis = BasisSet::build("STO-3G", &moved).unwrap();
    let moved_state = state(&ctx, &moved, &moved_basis, Convention::Roothaan);
    let rotated = gradient(&ctx, &moved, &moved_basis, &moved_state).unwrap();
    let expected: Vec<_> = a.components.iter().map(|g| [-g[1], g[0], g[2]]).collect();
    near(&expected, &rotated.components, 2e-8);
}

#[test]
fn exact_short_retained_admission_thread_bits_and_live_cancellation_without_scf() {
    struct Events {
        iterations: AtomicUsize,
        cancel: Option<Ctx>,
    }
    impl ProgressSink for Events {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::Relaxed);
            }
            if matches!(p.detail, Detail::Enter)
                && p.stage.ends_with("gradient/analytic-rohf")
                && let Some(ctx) = &self.cancel
            {
                assert!(ctx.memory().used() > 0);
                ctx.cancel_token().cancel();
            }
        }
    }
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = state(&Ctx::new(), &mol, &basis, Convention::Roothaan);
    let plan = work_plan(&Ctx::new(), &mol, &basis).unwrap();
    let events = Arc::new(Events {
        iterations: AtomicUsize::new(0),
        cancel: None,
    });
    let ctx = Ctx::new()
        .with_memory_limit(plan.required_bytes)
        .with_progress(events.clone());
    let first = gradient(&ctx, &mol, &basis, &reference).unwrap();
    assert_eq!(ctx.memory().used(), plan.output_bytes);
    assert!(matches!(
        gradient(&ctx, &mol, &basis, &reference),
        Err(QError::MemoryExceeded { .. })
    ));
    let expected = first.components.clone();
    drop(first);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(events.iterations.load(Ordering::Relaxed), 0);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| gradient(&ctx, &mol, &basis, &reference).unwrap());
        assert_eq!(
            expected
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            got.components
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
    let short = Ctx::new().with_memory_limit(plan.required_bytes - 1);
    assert!(matches!(
        gradient(&short, &mol, &basis, &reference),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let cancelled = base.clone().with_progress(Arc::new(Events {
        iterations: AtomicUsize::new(0),
        cancel: Some(base),
    }));
    assert!(matches!(
        gradient(&cancelled, &mol, &basis, &reference),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn malformed_states_and_basis_are_refused_and_broader_shapes_are_admitted() {
    let ctx = Ctx::new();
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = state(&ctx, &mol, &basis, Convention::Roothaan);
    for case in 0..8 {
        let mut bad = reference.clone();
        match case {
            0 => bad.density_alpha.set(0, 0, f64::NAN),
            1 => bad.energy_electronic += 0.1,
            2 => bad.occupation.beta += 1,
            3 => bad.coefficients = Matrix::zeros(basis.n_functions(), 1),
            4 => bad.coefficients.set(0, 0, bad.coefficients.get(0, 0) + 0.1),
            5 => bad.density_beta.set(0, 0, bad.density_beta.get(0, 0) + 0.1),
            6 => bad.energy_total = f64::NAN,
            _ => {
                bad.fitting = Some(driver::FittingInfo {
                    auxiliary: "test",
                    naux: 1,
                    naux_offered: 1,
                    compression: 1.,
                    error_estimate: 0.,
                });
            }
        }
        assert!(gradient(&ctx, &mol, &basis, &bad).is_err(), "case {case}");
        assert_eq!(ctx.memory().used(), 0);
    }
    for case in 0..3 {
        let mut bad = basis.clone();
        match case {
            0 => bad.shells[0].atom = mol.len(),
            1 => bad.shells[0].center.x += 0.1,
            _ => bad.shells[0].l = 7,
        }
        assert!(work_plan(&ctx, &mol, &bad).is_err());
    }
    let many = Molecule::new(
        (0..33)
            .map(|i| Atom::new("H", Point::bohr(f64::from(i) * 4., 0., 0.)).unwrap())
            .collect(),
        0,
        34,
    )
    .unwrap();
    let many_basis = BasisSet::build("STO-3G", &many).unwrap();
    assert_eq!(many_basis.n_functions(), 33);
    assert!(work_plan(&ctx, &many, &many_basis).is_ok());
    // A contracted shell beyond the AD primitive limit also executes, not
    // merely plans; a one-electron atom has an exactly zero force.
    let atom = Molecule::new(vec![Atom::new("H", Point::bohr(0., 0., 0.)).unwrap()], 0, 2).unwrap();
    let basis = BasisSet {
        name: "13-primitives".into(),
        shells: vec![
            Shell::new(
                0,
                (0..13).map(|i| 0.3 + f64::from(i) * 0.1).collect(),
                &[1.; 13],
                atom.atoms[0].position,
                0,
            )
            .unwrap(),
        ],
    };
    let reference = state(&ctx, &atom, &basis, Convention::Roothaan);
    let result = gradient(&ctx, &atom, &basis, &reference).unwrap();
    near(&result.components, &[[0.; 3]], 2e-10);
}

#[test]
fn trailing_atoms_without_basis_functions_and_empty_occupation_are_supported() {
    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2.1, 0.3, -0.2)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet {
        name: "one-centre".into(),
        shells: vec![Shell::new(0, vec![0.7], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let reference = state(&ctx, &mol, &basis, Convention::Roothaan);
    let result = gradient(&ctx, &mol, &basis, &reference).unwrap();
    for coordinate in 0..6 {
        let mut d = [[0.; 3]; 2];
        d[coordinate / 3][coordinate % 3] = 1.;
        for step in [2e-4, 1e-4] {
            let fd = difference(&ctx, &mol, &basis, &d, Convention::Roothaan, step);
            assert!((result.components[coordinate / 3][coordinate % 3] - fd).abs() < 2e-6);
        }
    }
    let empty = Molecule::new(vec![mol.atoms[0].clone()], 1, 1).unwrap();
    let reference = state(&ctx, &empty, &basis, Convention::Roothaan);
    let zero = gradient(&ctx, &empty, &basis, &reference).unwrap();
    near(&zero.components, &[[0.; 3]], 2e-10);
}

#[test]
fn energy_consistency_does_not_replace_shared_stationarity() {
    let ctx = Ctx::new();
    let mol = radical();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut bad = state(&ctx, &mol, &basis, Convention::Roothaan);
    let (i, j) = (0, bad.occupation.alpha);
    for row in 0..bad.coefficients.rows() {
        let x = bad.coefficients.get(row, i);
        let y = bad.coefficients.get(row, j);
        bad.coefficients.set(row, i, 0.8 * x + 0.6 * y);
        bad.coefficients.set(row, j, -0.6 * x + 0.8 * y);
    }
    let n = basis.n_functions();
    bad.density_alpha =
        driver::density_from_coefficients(&bad.coefficients, bad.occupation.alpha, n, 1.);
    bad.density_beta =
        driver::density_from_coefficients(&bad.coefficients, bad.occupation.beta, n, 1.);
    let prep = driver::prepare(
        &ctx,
        &mol,
        &basis,
        &MdEngine,
        controls(),
        bad.occupation.alpha,
    )
    .unwrap();
    let (ja, ka, jb, kb) = prep
        .eri
        .build_jk_pair(&ctx, &bad.density_alpha, &bad.density_beta)
        .unwrap();
    let common = prep.h_core.axpy(1., &ja).unwrap().axpy(1., &jb).unwrap();
    let fa = common.axpy(-1., &ka).unwrap();
    let fb = common.axpy(-1., &kb).unwrap();
    bad.energy_electronic = 0.5
        * (driver::trace_product(&bad.density_total().unwrap(), &prep.h_core)
            + driver::trace_product(&bad.density_alpha, &fa)
            + driver::trace_product(&bad.density_beta, &fb));
    bad.energy_total = bad.energy_electronic + bad.energy_nuclear;
    let error = gradient(&ctx, &mol, &basis, &bad).unwrap_err();
    assert!(error.to_string().contains("stationarity"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}
