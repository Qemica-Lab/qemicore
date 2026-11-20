use super::*;
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Point};

mod hybrid;

fn fixture(pure: bool) -> (Molecule, BasisSet, Matrix<f64>, Matrix<f64>) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.4, 0.3, -0.2)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let mut shells = Vec::new();
    for (l, atom) in [(0, 0), (1, 1), (2, 0)] {
        let mut shell = Shell::new(
            l,
            vec![0.7, 0.3],
            &[0.8, 0.2],
            mol.atoms[atom].position,
            atom,
        )
        .unwrap();
        shell.pure = pure;
        shells.push(shell);
    }
    let basis = BasisSet {
        name: "mixed derivative test".into(),
        shells,
    };
    let n = basis.n_functions();
    let mut p = Matrix::square(n);
    let mut w = Matrix::square(n);
    for a in 0..n {
        for b in 0..n {
            let distance = f64::from(u32::try_from(a.abs_diff(b)).unwrap());
            p.set(a, b, 0.1 / (1. + distance));
            w.set(a, b, -0.2 / (1. + distance));
        }
    }
    (mol, basis, p, w)
}

#[test]
fn contracted_cartesian_and_pure_spd_mixed_channels_match_two_steps() {
    let ctx = Ctx::new();
    let a = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
    let b = [[0.1, 0.3, -0.2], [0.4, -0.1, 0.2]];
    for pure in [false, true] {
        let (mol, basis, p, w) = fixture(pure);
        let got = rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &a, &b).unwrap();
        let first = super::super::rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &a).unwrap();
        let second = super::super::rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &b).unwrap();
        assert_eq!(got.value.value.to_bits(), first.value.to_bits());
        assert_eq!(got.value.derivative.to_bits(), first.derivative.to_bits());
        assert!((got.derivative.value - second.derivative).abs() < 1e-12);
        let swapped = rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &b, &a).unwrap();
        assert!((got.derivative.derivative - swapped.derivative.derivative).abs() < 1e-12);
        for step in [2e-4, 1e-4] {
            let at = |h: f64| {
                let mut moved = mol.clone();
                for (atom, d) in moved.atoms.iter_mut().zip(b) {
                    atom.position.x += h * d[0];
                    atom.position.y += h * d[1];
                    atom.position.z += h * d[2];
                }
                let mut basis = basis.clone();
                for shell in &mut basis.shells {
                    shell.center = moved.atoms[shell.atom].position;
                }
                super::super::rhf_lagrangian(&ctx, &moved, &basis, &p, &w, &a)
                    .unwrap()
                    .derivative
            };
            let fd = (at(step) - at(-step)) / (2. * step);
            assert!(
                (got.derivative.derivative - fd).abs() < 2e-6,
                "pure {pure}, mixed {} vs {fd}",
                got.derivative.derivative
            );
        }
        let scaled = rhf_lagrangian(
            &ctx,
            &mol,
            &basis,
            &p,
            &w,
            &a.map(|d| d.map(|x| -2. * x)),
            &b,
        )
        .unwrap();
        assert!((scaled.derivative.derivative + 2. * got.derivative.derivative).abs() < 1e-12);
    }
}

#[test]
fn mixed_contraction_validates_seeds_weights_memory_and_cancellation() {
    let (mol, basis, p, w) = fixture(true);
    let direction = [[0.; 3]; 2];
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &direction, &direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    for (first, second) in [
        (&[][..], &direction[..]),
        (&direction[..], &[][..]),
        (&[[f64::NAN; 3]; 2][..], &direction[..]),
        (&direction[..], &[[f64::INFINITY; 3]; 2][..]),
    ] {
        assert_eq!(
            rhf_lagrangian(&ctx, &mol, &basis, &p, &w, first, second)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut bad = p.clone();
    bad.set(0, 1, 2.);
    assert!(rhf_lagrangian(&ctx, &mol, &basis, &bad, &w, &direction, &direction).is_err());
    assert!(
        rhf_lagrangian(
            &ctx,
            &mol,
            &basis,
            &p,
            &Matrix::square(1),
            &direction,
            &direction
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &direction, &direction)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}

// Independent first-order route: assemble AO overlap/core/spin Focks, then
// contract their values and tangents, rather than the scalar Gamma traversal.
fn spin_first(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    p: [&Matrix<f64>; 2],
    w: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> [f64; 2] {
    spin_first_hybrid(ctx, mol, basis, p, w, direction, 1.)
}

fn spin_first_hybrid(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    p: [&Matrix<f64>; 2],
    w: &Matrix<f64>,
    direction: &[[f64; 3]],
    exact_exchange: f64,
) -> [f64; 2] {
    let t = super::super::response::unrestricted::assemble_hybrid(
        ctx,
        mol,
        basis,
        p,
        direction,
        exact_exchange,
    )
    .unwrap();
    let mut out = [t.nuclear.value, t.nuclear.derivative];
    for (channel, (s, h, f)) in [
        (&t.overlap, &t.core, &t.fock),
        (
            &t.overlap_derivative,
            &t.core_derivative,
            &t.fock_derivative,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for a in 0..w.rows() {
            for b in 0..w.cols() {
                out[channel] -= w.get(a, b) * s.get(a, b);
                for spin in 0..2 {
                    out[channel] += 0.5 * p[spin].get(a, b) * (h.get(a, b) + f[spin].get(a, b));
                }
            }
        }
    }
    out
}

#[test]
fn uhf_mixed_spd_channels_match_independent_spin_contractions_at_two_steps() {
    let ctx = Ctx::new();
    let a = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
    let b = [[0.1, 0.3, -0.2], [0.4, -0.1, 0.2]];
    for pure in [false, true] {
        let (mol, basis, pa, w) = fixture(pure);
        let mut pb = Matrix::square(pa.rows());
        pb.set(0, 0, 0.3);
        pb.set(0, 1, -0.04);
        pb.set(1, 0, -0.04);
        let p = [&pa, &pb];
        let got = uhf_lagrangian(&ctx, &mol, &basis, p, &w, &a, &b).unwrap();
        let first = spin_first(&ctx, &mol, &basis, p, &w, &a);
        let second = spin_first(&ctx, &mol, &basis, p, &w, &b);
        // Predeclared gates: direct first-channel contractions 2e-11; mixed
        // derivative 2e-6 at both 2e-4 and 1e-4 Bohr (same as the RHF proof).
        assert!((got.value.value - first[0]).abs() < 2e-11);
        assert!((got.value.derivative - first[1]).abs() < 2e-11);
        assert!((got.derivative.value - second[1]).abs() < 2e-11);
        for step in [2e-4, 1e-4] {
            let at = |h: f64| {
                let mut moved = mol.clone();
                for (atom, d) in moved.atoms.iter_mut().zip(b) {
                    atom.position = Point::bohr(
                        atom.position.x + h * d[0],
                        atom.position.y + h * d[1],
                        atom.position.z + h * d[2],
                    );
                }
                let mut basis = basis.clone();
                for shell in &mut basis.shells {
                    shell.center = moved.atoms[shell.atom].position;
                }
                spin_first(&ctx, &moved, &basis, p, &w, &a)[1]
            };
            let fd = (at(step) - at(-step)) / (2. * step);
            assert!(
                (got.derivative.derivative - fd).abs() < 2e-6,
                "pure {pure}, step {step}: {} vs {fd}",
                got.derivative.derivative
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn uhf_mixed_spin_limits_direction_symmetry_and_threads() {
    let (mol, _, _, _) = fixture(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let p = Matrix::identity(n);
    let zero = Matrix::square(n);
    let total = p.axpy(1., &p).unwrap();
    let a = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
    let b = [[0.1, 0.3, -0.2], [0.4, -0.1, 0.2]];
    let ctx = Ctx::new();
    let get = |spins, w, first, second| {
        channels(uhf_lagrangian(&ctx, &mol, &basis, spins, w, first, second).unwrap())
    };
    let rhf = channels(rhf_lagrangian(&ctx, &mol, &basis, &total, &p, &a, &b).unwrap());
    let closed = get([&p, &p], &p, &a, &b);
    for (a, b) in rhf.into_iter().zip(closed) {
        assert!((a - b).abs() < 2e-12);
    }
    let baseline = get([&p, &zero], &p, &a, &b);
    let spin_swapped = get([&zero, &p], &p, &a, &b);
    assert_eq!(baseline.map(f64::to_bits), spin_swapped.map(f64::to_bits));
    let swapped = get([&p, &zero], &p, &b, &a);
    for (x, y) in [baseline[0], baseline[2], baseline[1], baseline[3]]
        .into_iter()
        .zip(swapped)
    {
        assert!((x - y).abs() < 2e-12);
    }
    let scaled_direction = a.map(|d| d.map(|x| -2. * x));
    let scaled = get([&p, &zero], &p, &scaled_direction, &b);
    assert!((scaled[3] + 2. * baseline[3]).abs() < 2e-12);
    let translation = get([&p, &zero], &p, &[[0.2, -0.3, 0.1]; 2], &b);
    assert!(translation[1].abs() < 2e-12 && translation[3].abs() < 2e-12);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| get([&p, &zero], &p, &a, &b));
        assert_eq!(got.map(f64::to_bits), baseline.map(f64::to_bits));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn uhf_mixed_one_orbital_self_interaction_cancels_in_all_channels() {
    let (mol, _, _, _) = fixture(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let zero = Matrix::square(n);
    let mut p = Matrix::square(n);
    p.set(0, 0, 0.7);
    let twice = p.axpy(1., &p).unwrap();
    let a = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
    let b = [[0.1, 0.3, -0.2], [0.4, -0.1, 0.2]];
    let ctx = Ctx::new();
    let get = |p| channels(uhf_lagrangian(&ctx, &mol, &basis, [p, &zero], &zero, &a, &b).unwrap());
    for ((two, one), none) in get(&twice).into_iter().zip(get(&p)).zip(get(&zero)) {
        assert!((two - 2. * one + none).abs() < 2e-12);
    }
}

#[test]
fn uhf_mixed_refusals_and_exact_workspace_release() {
    let (mol, _, _, _) = fixture(false);
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let n = basis.n_functions();
    let p = Matrix::identity(n);
    let d = [[0.; 3]; 2];
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    uhf_lagrangian(&exact, &mol, &basis, [&p, &p], &p, &d, &d).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert_eq!(
        uhf_lagrangian(&short, &mol, &basis, [&p, &p], &p, &d, &d)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for spin in 0..2 {
        for case in 0..4 {
            let mut bad = p.clone();
            match case {
                0 => bad = Matrix::square(n + 1),
                1 => bad.set(0, 0, f64::NAN),
                2 => bad.set(0, 1, 0.1),
                _ => bad.set(0, 0, f64::MAX),
            }
            let other = if case == 3 { &bad } else { &p };
            let mut spins = [other; 2];
            spins[spin] = &bad;
            assert_eq!(
                uhf_lagrangian(&exact, &mol, &basis, spins, &p, &d, &d)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(exact.memory().used(), 0);
        }
    }
    for (first, second) in [(&[][..], &d[..]), (&d[..], &[[f64::NAN; 3]; 2][..])] {
        assert!(uhf_lagrangian(&exact, &mol, &basis, [&p, &p], &p, first, second).is_err());
    }
    assert!(uhf_lagrangian(&exact, &mol, &basis, [&p, &p], &Matrix::square(1), &d, &d).is_err());
    exact.cancel_token().cancel();
    assert_eq!(
        uhf_lagrangian(&exact, &mol, &basis, [&p, &p], &p, &d, &d)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}
