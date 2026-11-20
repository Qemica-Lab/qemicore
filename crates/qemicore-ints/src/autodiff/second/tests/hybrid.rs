//! Mixed integral-only hybrid derivatives; no XC or relaxed Hessian claim.
use super::*;

const FIRST: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
const SECOND: [[f64; 3]; 2] = [[0.1, 0.3, -0.2], [0.4, -0.1, 0.2]];

#[test]
fn mixed_hybrid_spd_matches_independent_fock_contractions_at_both_steps() {
    let ctx = Ctx::new();
    // Gates fixed before execution, matching the existing HF mixed proof:
    // 2e-11 for value/first channels; 2e-6 for BOTH mixed-difference steps.
    for pure in [false, true] {
        let (mol, basis, pa, w) = fixture(pure);
        let mut pb = Matrix::square(pa.rows());
        pb.set(0, 0, 0.3);
        pb.set(0, 1, -0.04);
        pb.set(1, 0, -0.04);
        let p = [&pa, &pb];
        for fraction in [0., 0.2, 0.25] {
            let got = channels(
                hybrid_lagrangian(&ctx, &mol, &basis, p, &w, &FIRST, &SECOND, fraction).unwrap(),
            );
            let first = spin_first_hybrid(&ctx, &mol, &basis, p, &w, &FIRST, fraction);
            let second = spin_first_hybrid(&ctx, &mol, &basis, p, &w, &SECOND, fraction);
            for (actual, expected) in got[..3].iter().zip([first[0], first[1], second[1]]) {
                assert!((actual - expected).abs() < 2e-11);
            }
            for step in [2e-4, 1e-4] {
                let at = |h: f64| {
                    let mut moved = mol.clone();
                    for (atom, direction) in moved.atoms.iter_mut().zip(SECOND) {
                        atom.position = Point::bohr(
                            atom.position.x + h * direction[0],
                            atom.position.y + h * direction[1],
                            atom.position.z + h * direction[2],
                        );
                    }
                    let mut moved_basis = basis.clone();
                    for shell in &mut moved_basis.shells {
                        shell.center = moved.atoms[shell.atom].position;
                    }
                    spin_first_hybrid(&ctx, &moved, &moved_basis, p, &w, &FIRST, fraction)[1]
                };
                let expected = (at(step) - at(-step)) / (2. * step);
                assert!(
                    (got[3] - expected).abs() < 2e-6,
                    "pure={pure} fraction={fraction} step={step}: {} vs {expected}",
                    got[3]
                );
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn mixed_hybrid_hf_pure_limits_spin_direction_covariance_and_threads() {
    let (mol, _, _, _) = fixture(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(basis.n_functions());
    let zero = Matrix::square(p.rows());
    let ctx = Ctx::new();
    let get = |spins: [&Matrix<f64>; 2], first: &[[f64; 3]], second: &[[f64; 3]], fraction: f64| {
        channels(hybrid_lagrangian(&ctx, &mol, &basis, spins, &p, first, second, fraction).unwrap())
    };
    let spins = [&p, &zero];
    let hf = get(spins, &FIRST, &SECOND, 1.);
    let uhf = channels(uhf_lagrangian(&ctx, &mol, &basis, spins, &p, &FIRST, &SECOND).unwrap());
    assert_eq!(hf.map(f64::to_bits), uhf.map(f64::to_bits));
    let pure = get(spins, &FIRST, &SECOND, 0.);
    assert_eq!(
        pure.map(f64::to_bits),
        get(spins, &FIRST, &SECOND, -0.).map(f64::to_bits)
    );
    let fraction = 0.25;
    let baseline = get(spins, &FIRST, &SECOND, fraction);
    // The fixed-weight integral contraction is affine in exact exchange.
    for ((actual, hf), pure) in baseline.into_iter().zip(hf).zip(pure) {
        assert!((actual - (pure + fraction * (hf - pure))).abs() < 2e-12);
    }
    // Equal spin weights reduce to the pre-existing RHF proof at a_x=1.
    let total = p.axpy(1., &p).unwrap();
    let rhf = channels(rhf_lagrangian(&ctx, &mol, &basis, &total, &p, &FIRST, &SECOND).unwrap());
    for (a, b) in rhf.into_iter().zip(get([&p, &p], &FIRST, &SECOND, 1.)) {
        assert!((a - b).abs() < 2e-12);
    }
    assert_eq!(
        baseline.map(f64::to_bits),
        get([&zero, &p], &FIRST, &SECOND, fraction).map(f64::to_bits)
    );
    let swapped = get(spins, &SECOND, &FIRST, fraction);
    for (a, b) in [baseline[0], baseline[2], baseline[1], baseline[3]]
        .into_iter()
        .zip(swapped)
    {
        assert!((a - b).abs() < 2e-12);
    }
    let scaled_direction = FIRST.map(|d| d.map(|x| -2. * x));
    let scaled = get(spins, &scaled_direction, &SECOND, fraction);
    assert!((scaled[3] + 2. * baseline[3]).abs() < 2e-12);
    let translation = get(spins, &[[0.2, -0.3, 0.1]; 2], &SECOND, fraction);
    assert!(translation[1].abs() < 2e-12 && translation[3].abs() < 2e-12);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| get(spins, &FIRST, &SECOND, fraction));
        assert_eq!(got.map(f64::to_bits), baseline.map(f64::to_bits));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_hybrid_validates_fractions_weights_seeds_and_releases_admission() {
    let (mol, _, _, _) = fixture(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let p = Matrix::identity(basis.n_functions());
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let run = |ctx: &Ctx,
               spins: [&Matrix<f64>; 2],
               first: &[[f64; 3]],
               second: &[[f64; 3]],
               fraction: f64| {
        hybrid_lagrangian(ctx, &mol, &basis, spins, &p, first, second, fraction)
    };
    for fraction in [0., 0.25, 1.] {
        run(&exact, [&p, &p], &FIRST, &SECOND, fraction).unwrap();
        assert_eq!(exact.memory().used(), 0);
    }
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        run(&short, [&p, &p], &FIRST, &SECOND, 0.25)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for fraction in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            run(&exact, [&p, &p], &FIRST, &SECOND, fraction)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(exact.memory().used(), 0);
    }
    for spin in 0..2 {
        for case in 0..4 {
            let mut bad = p.clone();
            match case {
                0 => bad = Matrix::square(p.rows() + 1),
                1 => bad.set(0, 0, f64::NAN),
                2 => bad.set(0, 1, 0.1),
                _ => bad.set(0, 0, f64::MAX),
            }
            let mut spins = [if case == 3 { &bad } else { &p }; 2];
            spins[spin] = &bad;
            assert_eq!(
                run(&exact, spins, &FIRST, &SECOND, 0.25)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(exact.memory().used(), 0);
        }
    }
    for (first, second) in [
        (&[][..], &SECOND[..]),
        (&FIRST[..], &[[f64::NAN; 3]; 2][..]),
    ] {
        assert_eq!(
            run(&exact, [&p, &p], first, second, 0.25)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(exact.memory().used(), 0);
    }
    exact.cancel_token().cancel();
    assert_eq!(
        run(&exact, [&p, &p], &FIRST, &SECOND, 0.25)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}
