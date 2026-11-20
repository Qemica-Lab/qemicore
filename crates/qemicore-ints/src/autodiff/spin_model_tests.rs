use super::{rhf_model_lagrangian, second, uhf_model_lagrangian};
use crate::relativistic::{
    ecp,
    semilocal::{Site, analytic},
};
use crate::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::{dense::Matrix, dual::Dual};

const DIRECTION: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];

mod hybrid;

fn fixture(pure: bool, spd: bool) -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let labels = if spd {
        vec![(0, 0), (1, 1), (2, 0)]
    } else {
        vec![(0, 0), (0, 1)]
    };
    let basis = BasisSet {
        name: "synthetic spin-model contraction".into(),
        shells: labels
            .into_iter()
            .map(|(l, atom)| {
                let mut s = Shell::new(
                    l,
                    vec![0.7, 0.3],
                    &[0.8, 0.2],
                    mol.atoms[atom].position,
                    atom,
                )
                .unwrap();
                s.pure = pure;
                s
            })
            .collect(),
    };
    let model = SemilocalEcp::new(
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
        vec![
            ProjectorChannel::new(
                0,
                vec![
                    GaussianTerm::new(-2, 0.6, 0.03).unwrap(),
                    GaussianTerm::new(0, 256., 0.02).unwrap(),
                    GaussianTerm::new(0, 0.004, 0.001).unwrap(),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, model)
}

fn weights(n: usize) -> [Matrix<f64>; 3] {
    let mut matrices = [Matrix::square(n), Matrix::square(n), Matrix::square(n)];
    for a in 0..n {
        for b in 0..n {
            let distance = f64::from(u32::try_from(a.abs_diff(b)).unwrap());
            matrices[0].set(a, b, 0.12 / (1. + distance));
            matrices[1].set(
                a,
                b,
                if a == b {
                    0.03
                } else {
                    -0.01 / (2. + distance)
                },
            );
            matrices[2].set(a, b, -0.2 / (1. + distance));
        }
    }
    matrices
}

fn settings() -> analytic::wide::DirectionalSettings {
    analytic::wide::DirectionalSettings {
        value: analytic::wide::Settings {
            tolerance: 1e-12,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    direction: &[[f64; 3]],
) -> ecp::LocalDirectionalTerms {
    analytic::wide::directional_terms_on_finest_mesh(
        ctx,
        mol,
        basis,
        &[Site {
            atom: 0,
            potential: model,
        }],
        direction,
        settings(),
    )
    .unwrap()
    .hamiltonian
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(a, b)| a * b)
        .sum()
}

// Independent ordinary-value J/K contraction, not the streamed AD Gamma loop.
fn value(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    p: [&Matrix<f64>; 2],
    w: &Matrix<f64>,
) -> f64 {
    hybrid_value(ctx, mol, basis, model, p, w, 1.0)
}

fn hybrid_value(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    p: [&Matrix<f64>; 2],
    w: &Matrix<f64>,
    exact_exchange: f64,
) -> f64 {
    let potential = analytic::wide::terms(
        ctx,
        mol,
        basis,
        &[Site {
            atom: 0,
            potential: model,
        }],
        settings().value,
    )
    .unwrap()
    .hamiltonian;
    let kinetic = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let overlap = MdEngine
        .one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening { threshold: 0. }, Derivative::Value)
        .unwrap();
    let (ja, ka) = crate::two_electron::build_jk(ctx, p[0], &eri).unwrap();
    let (jb, kb) = crate::two_electron::build_jk(ctx, p[1], &eri).unwrap();
    let total = p[0].axpy(1., p[1]).unwrap();
    potential.nuclear_repulsion
        + trace(&total, &kinetic.axpy(1., &potential.attraction).unwrap())
        + 0.5 * trace(&total, &ja.axpy(1., &jb).unwrap())
        - (0.5 * exact_exchange) * (trace(p[0], &ka) + trace(p[1], &kb))
        - trace(w, &overlap)
}

fn displaced(mol: &Molecule, basis: &BasisSet, step: f64) -> (Molecule, BasisSet) {
    let mut moved = mol.clone();
    for (atom, d) in moved.atoms.iter_mut().zip(DIRECTION) {
        atom.position.x += step * d[0];
        atom.position.y += step * d[1];
        atom.position.z += step * d[2];
    }
    let mut shifted = basis.clone();
    for s in &mut shifted.shells {
        s.center = moved.atoms[s.atom].position;
    }
    (moved, shifted)
}

#[test]
fn wide_cartesian_and_pure_spd_match_independent_values_and_two_step_derivatives() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for pure in [false, true] {
        let (mol, basis, model) = fixture(pure, true);
        let [pa, pb, w] = weights(basis.n_functions());
        let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
        assert_eq!(
            (
                t.hamiltonian.occupation.alpha,
                t.hamiltonian.occupation.beta
            ),
            (1, 0)
        );
        assert_eq!(t.hamiltonian.effective_charges, [1, 1]);
        assert!(
            analytic::terms(
                &ctx,
                &mol,
                &basis,
                &[Site {
                    atom: 0,
                    potential: &model
                }],
                analytic::Settings::default()
            )
            .is_err()
        );
        let got = uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &w, &DIRECTION, &t).unwrap();
        let expected = value(&ctx, &mol, &basis, &model, [&pa, &pb], &w);
        assert!(
            (got.value - expected).abs() < 2e-11,
            "{pure}: {} vs {expected}",
            got.value
        );
        for step in [2e-4, 1e-4] {
            let at = |h| {
                let (m, b) = displaced(&mol, &basis, h);
                value(&ctx, &m, &b, &model, [&pa, &pb], &w)
            };
            let fd = (at(step) - at(-step)) / (2. * step);
            assert!(
                (got.derivative - fd).abs() < 1e-6,
                "{pure} {step}: {} vs {fd}",
                got.derivative
            );
        }
        let zero = Matrix::square(basis.n_functions());
        let no_pulay =
            uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &zero, &DIRECTION, &t).unwrap();
        assert!((got.derivative - no_pulay.derivative).abs() > 1e-4);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn all_electron_channels_match_existing_spin_resolved_hyperdual_contraction() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (mol, basis, _) = fixture(pure, true);
        let [pa, pb, w] = weights(basis.n_functions());
        let t = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &DIRECTION).unwrap();
        let got = uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &w, &DIRECTION, &t).unwrap();
        let want = second::uhf_lagrangian(
            &ctx,
            &mol,
            &basis,
            [&pa, &pb],
            &w,
            &DIRECTION,
            &[[0.; 3]; 2],
        )
        .unwrap();
        assert!((got.value - want.value.value).abs() < 2e-11);
        assert!((got.derivative - want.value.derivative).abs() < 2e-11);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn closed_shell_and_spin_swap_limits_preserve_total_and_same_spin_exchange() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let [pa, pb, w] = weights(basis.n_functions());
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    let get = |p| uhf_model_lagrangian(&ctx, &mol, &basis, p, &w, &DIRECTION, &t).unwrap();
    let a = get([&pa, &pb]);
    let b = get([&pb, &pa]);
    assert_eq!(
        (a.value.to_bits(), a.derivative.to_bits()),
        (b.value.to_bits(), b.derivative.to_bits())
    );
    let total = pa.axpy(1., &pa).unwrap();
    let closed = get([&pa, &pa]);
    let rhf = rhf_model_lagrangian(&ctx, &mol, &basis, &total, &w, &DIRECTION, &t).unwrap();
    assert_eq!(
        (closed.value.to_bits(), closed.derivative.to_bits()),
        (rhf.value.to_bits(), rhf.derivative.to_bits())
    );
    let total = pa.axpy(1., &pb).unwrap();
    let wrongly_closed =
        rhf_model_lagrangian(&ctx, &mol, &basis, &total, &w, &DIRECTION, &t).unwrap();
    assert!((a.value - wrongly_closed.value).abs() > 1e-4);
}

#[test]
fn one_electron_has_no_self_interaction_and_zero_weights_use_only_supplied_ions() {
    let ctx = Ctx::new();
    let (mol, mut basis, model) = fixture(false, false);
    basis.shells.truncate(1);
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    let one = Matrix::identity(1);
    let zero = Matrix::square(1);
    let got =
        uhf_model_lagrangian(&ctx, &mol, &basis, [&one, &zero], &zero, &DIRECTION, &t).unwrap();
    let kinetic = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let want =
        t.hamiltonian.nuclear_repulsion + kinetic.get(0, 0) + t.hamiltonian.attraction.get(0, 0);
    assert!((got.value - want).abs() < 2e-12);
    // One normalized basis function follows its atom; kinetic has zero tangent.
    assert!(
        (got.derivative - t.nuclear_repulsion_derivative - t.attraction_derivative.get(0, 0)).abs()
            < 2e-12
    );
    let mut ions = t;
    ions.hamiltonian.nuclear_repulsion = 3.25;
    ions.nuclear_repulsion_derivative = -0.125;
    let got =
        uhf_model_lagrangian(&ctx, &mol, &basis, [&zero, &zero], &zero, &DIRECTION, &ions).unwrap();
    assert_eq!(got.value.to_bits(), 3.25_f64.to_bits());
    assert_eq!(got.derivative.to_bits(), (-0.125_f64).to_bits());
}

#[test]
fn direction_translation_and_worker_identity_preserve_both_channels() {
    let (mol, basis, model) = fixture(false, false);
    let [pa, pb, w] = weights(basis.n_functions());
    let ctx = Ctx::new();
    let get = |direction: &[[f64; 3]]| {
        let t = terms(&ctx, &mol, &basis, &model, direction);
        uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &w, direction, &t).unwrap()
    };
    let expected = get(&DIRECTION);
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let got = pool.install(|| get(&DIRECTION));
        assert_eq!(
            (got.value.to_bits(), got.derivative.to_bits()),
            (expected.value.to_bits(), expected.derivative.to_bits())
        );
    }
    for scale in [0., -2.] {
        let got = get(&DIRECTION.map(|d| d.map(|x| x * scale)));
        assert_eq!(got.value.to_bits(), expected.value.to_bits());
        assert!((got.derivative - scale * expected.derivative).abs() < 2e-12);
    }
    assert!(get(&[[0.2, -0.1, 0.3]; 2]).derivative.abs() < 2e-12);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_spin_weights_models_and_seeds_are_refused() {
    let ctx = Ctx::new();
    let (mol, basis, model) = fixture(false, false);
    let [pa, pb, w] = weights(basis.n_functions());
    let t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
    for spin in 0..2 {
        for case in 0..3 {
            let mut p = [pa.clone(), pb.clone()];
            match case {
                0 => p[spin] = Matrix::square(1),
                1 => p[spin].set(0, 0, f64::NAN),
                _ => p[spin].set(0, 1, 1.),
            }
            assert_eq!(
                uhf_model_lagrangian(&ctx, &mol, &basis, [&p[0], &p[1]], &w, &DIRECTION, &t)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
    }
    for case in 0..5 {
        let mut t = terms(&ctx, &mol, &basis, &model, &DIRECTION);
        match case {
            0 => t.hamiltonian.attraction.set(0, 0, f64::NAN),
            1 => t.attraction_derivative = Matrix::square(1),
            2 => t.attraction_derivative.set(0, 1, 1.),
            3 => t.nuclear_repulsion_derivative = f64::INFINITY,
            _ => t.hamiltonian.nuclear_repulsion = f64::NAN,
        }
        assert_eq!(
            uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &w, &DIRECTION, &t)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for d in [vec![], vec![[f64::NAN; 3]; 2]] {
        assert_eq!(
            uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &w, &d, &t)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut invalid_w = w.clone();
    invalid_w.set(0, 1, 1.);
    assert!(
        uhf_model_lagrangian(&ctx, &mol, &basis, [&pa, &pb], &invalid_w, &DIRECTION, &t).is_err()
    );
    let mut invalid_basis = basis.clone();
    invalid_basis.shells[0].exponents[0] = 1e300;
    assert!(
        uhf_model_lagrangian(&ctx, &mol, &invalid_basis, [&pa, &pb], &w, &DIRECTION, &t).is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_workspace_cancellation_and_finite_input_overflow_release_admission() {
    let ctx = Ctx::new().with_memory_limit(16 << 20);
    let (mol, basis, model) = fixture(false, false);
    let [pa, pb, w] = weights(basis.n_functions());
    let t = terms(&Ctx::new(), &mol, &basis, &model, &DIRECTION);
    let run = |ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>| -> qemicore_common::Result<Dual> {
        uhf_model_lagrangian(ctx, &mol, &basis, [a, b], &w, &DIRECTION, &t)
    };
    run(&ctx, &pa, &pb).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    for limit in [1, (16 << 20) - 1] {
        let short = Ctx::new().with_memory_limit(limit);
        assert_eq!(run(&short, &pa, &pb).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), 0);
    }
    let mut huge = pa.clone();
    huge.set(0, 0, f64::MAX);
    for b in [&huge, &pb] {
        assert_eq!(run(&ctx, &huge, b).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(run(&ctx, &pa, &pb).unwrap_err().code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
}
