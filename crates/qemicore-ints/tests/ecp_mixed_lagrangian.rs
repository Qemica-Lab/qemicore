//! Supplied mixed operators enter the fixed-weight Lagrangian exactly once.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    autodiff::{self, second, stationary::Weights},
    relativistic::{
        ecp,
        semilocal::{
            self,
            analytic::{self, extended},
        },
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::{dense::Matrix, dual::HyperDual};

const A: [[f64; 3]; 2] = [[0.3, -0.2, 0.5], [-0.1, 0.4, -0.2]];
const B: [[f64; 3]; 2] = [[-0.2, 0.1, 0.3], [0.4, -0.3, 0.1]];
fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a:e} != {b:e}, tolerance {tol:e}");
}
fn fixture(spd: bool, pure: bool) -> (Molecule, BasisSet, SemilocalEcp, [Matrix<f64>; 3]) {
    let mol = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.3, 0.4, -0.5)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let topology = if spd {
        vec![(0, 0), (1, 1), (2, 0)]
    } else {
        vec![(0, 0), (0, 1)]
    };
    let basis = BasisSet {
        name: "mixed contraction fixture".into(),
        shells: topology
            .into_iter()
            .map(|(l, atom)| {
                let mut s = Shell::new(
                    l,
                    vec![0.8, 0.35],
                    &[0.7, -0.2],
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
        LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, 0.3).unwrap()]).unwrap(),
        vec![ProjectorChannel::new(0, vec![GaussianTerm::new(2, 0.7, -0.1).unwrap()]).unwrap()],
    )
    .unwrap();
    let n = basis.n_functions();
    let weights = [0.12, 0.07, -0.2].map(|scale| {
        let mut p = Matrix::square(n);
        for a in 0..n {
            for b in 0..n {
                p.set(
                    a,
                    b,
                    scale / (1. + f64::from(u32::try_from(a.abs_diff(b)).unwrap())),
                );
            }
        }
        p
    });
    (mol, basis, model, weights)
}
fn weights(p: &[Matrix<f64>; 3]) -> Weights<'_> {
    Weights {
        alpha: &p[0],
        beta: &p[1],
        weighted: &p[2],
    }
}
fn env() -> extended::Envelope {
    extended::Envelope {
        exponent_ratio: 64,
        scaled_displacement: 8,
    }
}
fn terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    directions: [&[[f64; 3]]; 2],
) -> ecp::mixed::Terms {
    extended::mixed::terms(
        ctx,
        mol,
        basis,
        &[semilocal::Site {
            atom: 0,
            potential: model,
        }],
        directions,
        env(),
        extended::mixed::Settings::default(),
    )
    .unwrap()
    .hamiltonian
}
fn first(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    direction: &[[f64; 3]],
) -> ecp::LocalDirectionalTerms {
    extended::directional_terms_on_finest_mesh(
        ctx,
        mol,
        basis,
        &[semilocal::Site {
            atom: 0,
            potential: model,
        }],
        direction,
        env(),
        analytic::DirectionalSettings::default(),
    )
    .unwrap()
    .hamiltonian
}
fn displaced(mol: &Molecule, basis: &BasisSet, step: f64) -> (Molecule, BasisSet) {
    let mut m = mol.clone();
    let mut b = basis.clone();
    for (atom, d) in m.atoms.iter_mut().zip(B) {
        atom.position.x += step * d[0];
        atom.position.y += step * d[1];
        atom.position.z += step * d[2];
    }
    for shell in &mut b.shells {
        shell.center = m.atoms[shell.atom].position;
    }
    (m, b)
}

#[test]
fn semilocal_cartesian_pure_spd_match_first_channels_and_two_step_mixed_differences() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (mol, basis, model, p) = fixture(true, pure);
        let t = terms(&ctx, &mol, &basis, &model, [&A, &B]);
        let f = first(&ctx, &mol, &basis, &model, &A);
        let g = first(&ctx, &mol, &basis, &model, &B);
        let total = p[0].axpy(1., &p[1]).unwrap();
        // The displaced first-derivative terms depend on the geometry alone, so
        // each is built once and shared by every exchange fraction below.
        let moved = [2e-4, 1e-4].map(|h| {
            [h, -h].map(|step| {
                let (m, b) = displaced(&mol, &basis, step);
                let shifted = first(&ctx, &m, &b, &model, &A);
                (m, b, shifted)
            })
        });
        // RHF and three exchange fractions exercise distinct two-electron weights.
        for fraction in [None, Some(0.), Some(0.25), Some(1.)] {
            let get_first = |m: &Molecule,
                             b: &BasisSet,
                             t: &ecp::LocalDirectionalTerms,
                             d: &[[f64; 3]]| {
                match fraction {
                    None => autodiff::rhf_model_lagrangian(&ctx, m, b, &total, &p[2], d, t),
                    Some(x) => autodiff::hybrid_model_lagrangian(&ctx, m, b, &weights(&p), d, t, x),
                }
                .unwrap()
            };
            let got = channels(
                match fraction {
                    None => second::rhf_model_lagrangian(
                        &ctx,
                        &mol,
                        &basis,
                        &total,
                        &p[2],
                        [&A, &B],
                        &t,
                    ),
                    Some(x) => second::hybrid_model_lagrangian(
                        &ctx,
                        &mol,
                        &basis,
                        &weights(&p),
                        [&A, &B],
                        &t,
                        x,
                    ),
                }
                .unwrap(),
            );
            let v = get_first(&mol, &basis, &f, &A);
            let w = get_first(&mol, &basis, &g, &B);
            close(got[0], v.value, 2e-11);
            close(got[1], v.derivative, 2e-11);
            close(got[2], w.derivative, 2e-11);
            for (h, [plus, minus]) in [2e-4, 1e-4].into_iter().zip(&moved) {
                let at = |(m, b, shifted): &(Molecule, BasisSet, ecp::LocalDirectionalTerms)| {
                    get_first(m, b, shifted, &A).derivative
                };
                close(got[3], (at(plus) - at(minus)) / (2. * h), 2e-6);
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn all_electron_limit_matches_existing_mixed_contractions() {
    let ctx = Ctx::new();
    let (mol, basis, _, p) = fixture(false, false);
    let t = ecp::mixed::terms(&ctx, &mol, &basis, &[], [&A, &B]).unwrap();
    let total = p[0].axpy(1., &p[1]).unwrap();
    let rhf = channels(
        second::rhf_model_lagrangian(&ctx, &mol, &basis, &total, &p[2], [&A, &B], &t).unwrap(),
    );
    let want = channels(second::rhf_lagrangian(&ctx, &mol, &basis, &total, &p[2], &A, &B).unwrap());
    for (a, b) in rhf.into_iter().zip(want) {
        close(a, b, 2e-12);
    }
    for x in [0., 0.25, 1.] {
        let got = channels(
            second::hybrid_model_lagrangian(&ctx, &mol, &basis, &weights(&p), [&A, &B], &t, x)
                .unwrap(),
        );
        let want = channels(
            second::hybrid_lagrangian(&ctx, &mol, &basis, [&p[0], &p[1]], &p[2], &A, &B, x)
                .unwrap(),
        );
        for (a, b) in got.into_iter().zip(want) {
            close(a, b, 2e-12);
        }
    }
}

#[test]
fn supplied_channels_replace_ions_and_attraction_once_without_cross_channel_leakage() {
    let ctx = Ctx::new();
    let (mol, basis, model, p) = fixture(false, false);
    let mut t = terms(&ctx, &mol, &basis, &model, [&A, &B]);
    let get = |t: &ecp::mixed::Terms| {
        channels(
            second::hybrid_model_lagrangian(&ctx, &mol, &basis, &weights(&p), [&A, &B], t, 0.25)
                .unwrap(),
        )
    };
    let baseline = get(&t);
    // Independently perturb each supplied channel; fixed weights make its
    // response exactly P:deltaV + deltaIon, with no differentiated weights.
    for channel in 0..4 {
        let matrix = match channel {
            0 => &mut t.hamiltonian.attraction,
            1 | 2 => &mut t.attraction_first[channel - 1],
            _ => &mut t.attraction_mixed,
        };
        matrix.set(0, 1, matrix.get(0, 1) + 0.3);
        matrix.set(1, 0, matrix.get(1, 0) + 0.3);
        let ion = match channel {
            0 => &mut t.hamiltonian.nuclear_repulsion,
            1 | 2 => &mut t.nuclear_repulsion_first[channel - 1],
            _ => &mut t.nuclear_repulsion_mixed,
        };
        *ion += 0.7;
        let got = get(&t);
        for i in 0..4 {
            let delta = if i <= channel {
                0.7 + 0.6 * (p[0].get(0, 1) + p[1].get(0, 1))
            } else {
                0.
            };
            close(got[i] - baseline[i], delta, 2e-12);
        }
    }
    let zero = Matrix::square(basis.n_functions());
    let ion_only = channels(
        second::rhf_model_lagrangian(&ctx, &mol, &basis, &zero, &zero, [&A, &B], &t).unwrap(),
    );
    for (a, b) in ion_only.into_iter().zip([
        t.hamiltonian.nuclear_repulsion,
        t.nuclear_repulsion_first[0],
        t.nuclear_repulsion_first[1],
        t.nuclear_repulsion_mixed,
    ]) {
        close(a, b, 0.);
    }
}

#[test]
fn spin_limits_exchange_affinity_seed_identities_and_worker_bits() {
    let ctx = Ctx::new();
    let (mol, basis, model, p) = fixture(false, false);
    let t = terms(&ctx, &mol, &basis, &model, [&A, &B]);
    let zero = Matrix::square(basis.n_functions());
    let get =
        |pa: &Matrix<f64>, pb: &Matrix<f64>, x, d: [&[[f64; 3]]; 2], t: &ecp::mixed::Terms| {
            channels(
                second::hybrid_model_lagrangian(
                    &ctx,
                    &mol,
                    &basis,
                    &Weights {
                        alpha: pa,
                        beta: pb,
                        weighted: &p[2],
                    },
                    d,
                    t,
                    x,
                )
                .unwrap(),
            )
        };
    for pb in [&p[0], &p[1], &zero] {
        let none = get(&p[0], pb, 0., [&A, &B], &t);
        let full = get(&p[0], pb, 1., [&A, &B], &t);
        let hf = channels(
            second::uhf_model_lagrangian(&ctx, &mol, &basis, [&p[0], pb], &p[2], [&A, &B], &t)
                .unwrap(),
        );
        assert_eq!(full.map(f64::to_bits), hf.map(f64::to_bits));
        for x in [0., 0.25, 0.73, 1.] {
            let got = get(&p[0], pb, x, [&A, &B], &t);
            assert_eq!(
                got.map(f64::to_bits),
                get(pb, &p[0], x, [&A, &B], &t).map(f64::to_bits)
            );
            for i in 0..4 {
                close(got[i], none[i] + x * (full[i] - none[i]), 2e-12);
            }
        }
    }
    let total = p[0].axpy(1., &p[0]).unwrap();
    let rhf = channels(
        second::rhf_model_lagrangian(&ctx, &mol, &basis, &total, &p[2], [&A, &B], &t).unwrap(),
    );
    for (a, b) in rhf.into_iter().zip(get(&p[0], &p[0], 1., [&A, &B], &t)) {
        close(a, b, 2e-12);
    }
    let base = get(&p[0], &p[1], 0.25, [&A, &B], &t);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| get(&p[0], &p[1], 0.25, [&A, &B], &t))
                .map(f64::to_bits),
            base.map(f64::to_bits)
        );
    }
    let swapped = terms(&ctx, &mol, &basis, &model, [&B, &A]);
    for (a, b) in get(&p[0], &p[1], 0.25, [&B, &A], &swapped)
        .into_iter()
        .zip([base[0], base[2], base[1], base[3]])
    {
        close(a, b, 2e-12);
    }
    for (direction, scale) in [
        (A.map(|d| d.map(|x| -0.5 * x)), -0.5),
        ([[0.2, -0.1, 0.3]; 2], 0.),
        ([[0.; 3]; 2], 0.),
    ] {
        let t = terms(&ctx, &mol, &basis, &model, [&direction, &B]);
        let got = get(&p[0], &p[1], 0.25, [&direction, &B], &t);
        close(got[1], scale * base[1], 2e-12);
        close(got[3], scale * base[3], 2e-12);
    }
}

#[test]
fn all_model_channels_weights_seeds_and_fractions_are_guarded() {
    let ctx = Ctx::new();
    let (mol, basis, model, p) = fixture(false, false);
    let make = || terms(&ctx, &mol, &basis, &model, [&A, &B]);
    let t = make();
    let get = |ctx: &Ctx, p: &[Matrix<f64>; 3], d: [&[[f64; 3]]; 2], t: &ecp::mixed::Terms, x| {
        second::hybrid_model_lagrangian(ctx, &mol, &basis, &weights(p), d, t, x)
    };
    for channel in 0..4 {
        for case in 0..3 {
            let mut bad = make();
            let matrix = match channel {
                0 => &mut bad.hamiltonian.attraction,
                1 | 2 => &mut bad.attraction_first[channel - 1],
                _ => &mut bad.attraction_mixed,
            };
            match case {
                0 => *matrix = Matrix::square(1),
                1 => matrix.set(0, 0, f64::NAN),
                _ => matrix.set(0, 1, 42.),
            }
            assert_eq!(
                get(&ctx, &p, [&A, &B], &bad, 0.25).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        let mut bad = make();
        let ion = match channel {
            0 => &mut bad.hamiltonian.nuclear_repulsion,
            1 | 2 => &mut bad.nuclear_repulsion_first[channel - 1],
            _ => &mut bad.nuclear_repulsion_mixed,
        };
        *ion = f64::INFINITY;
        assert_eq!(
            get(&ctx, &p, [&A, &B], &bad, 0.25).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for slot in 0..3 {
        for case in 0..3 {
            let mut bad = p.clone();
            match case {
                0 => bad[slot] = Matrix::square(1),
                1 => bad[slot].set(0, 0, f64::NAN),
                _ => bad[slot].set(0, 1, 42.),
            }
            assert_eq!(
                get(&ctx, &bad, [&A, &B], &t, 0.25).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    for slot in 0..2 {
        for bad in [&[][..], &[[f64::NAN; 3]; 2][..], &[[1.01; 3]; 2][..]] {
            let mut d = [&A[..], &B[..]];
            d[slot] = bad;
            assert_eq!(
                get(&ctx, &p, d, &t, 0.25).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
    for x in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
        assert_eq!(
            get(&ctx, &p, [&A, &B], &t, x).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_live_parent_memory_numeric_failures_and_cancellation_refund() {
    let ctx = Ctx::new();
    let (mol, basis, model, p) = fixture(false, false);
    let t = terms(&ctx, &mol, &basis, &model, [&A, &B]);
    let get = |ctx: &Ctx, p: &[Matrix<f64>; 3], d: [&[[f64; 3]]; 2], t: &ecp::mixed::Terms, x| {
        second::hybrid_model_lagrangian(ctx, &mol, &basis, &weights(p), d, t, x)
    };
    let exact = Ctx::new().with_memory_limit(second::MODEL_WORKSPACE_BYTES);
    get(&exact, &p, [&A, &B], &t, 0.25).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let live = exact.reserve_memory(1).unwrap();
    assert_eq!(
        get(&exact, &p, [&A, &B], &t, 0.25).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    drop(live);
    let short = Ctx::new().with_memory_limit(second::MODEL_WORKSPACE_BYTES - 1);
    assert_eq!(
        get(&short, &p, [&A, &B], &t, 0.25).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let parent = Ctx::new().with_memory_limit(second::MODEL_WORKSPACE_BYTES);
    let funded = parent
        .reserve_memory(second::MODEL_WORKSPACE_BYTES)
        .unwrap();
    get(&funded, &p, [&A, &B], &t, 0.25).unwrap();
    assert_eq!(funded.memory().used(), 0);
    assert_eq!(parent.memory().used(), second::MODEL_WORKSPACE_BYTES);
    drop(funded);
    assert_eq!(parent.memory().used(), 0);
    let mut huge = p.clone();
    huge[0].set(0, 0, f64::MAX);
    huge[1].set(0, 0, f64::MAX);
    assert_eq!(
        get(&exact, &huge, [&A, &B], &t, 0.25).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(exact.memory().used(), 0);
    // Finite inputs may still overflow a computed contraction, independently
    // of overflow when summing the two spin densities.
    let mut overflow = p.clone();
    overflow[0].set(0, 0, 1e200);
    assert_eq!(
        get(&exact, &overflow, [&A, &B], &t, 0.25)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        get(&exact, &p, [&A, &B], &t, 0.25).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn embedded_paired_nah_mixed_contraction_matches_native_first_derivatives() {
    let ctx = Ctx::new();
    let mol = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| semilocal::Site { atom, potential })
        .collect();
    let basis = pair.basis();
    let envelope = extended::Envelope {
        exponent_ratio: 65536,
        scaled_displacement: 256,
    };
    let model = extended::mixed::terms(
        &ctx,
        &mol,
        basis,
        &sites,
        [&A, &B],
        envelope,
        extended::mixed::Settings::default(),
    )
    .unwrap();
    let n = basis.n_functions();
    let p = [Matrix::identity(n), Matrix::square(n), Matrix::identity(n)];
    let got = channels(
        second::hybrid_model_lagrangian(
            &ctx,
            &mol,
            basis,
            &weights(&p),
            [&A, &B],
            &model.hamiltonian,
            0.25,
        )
        .unwrap(),
    );
    let at = |m: &Molecule, b: &BasisSet| {
        let model = extended::directional_terms_on_finest_mesh(
            &ctx,
            m,
            b,
            &sites,
            &A,
            envelope,
            analytic::DirectionalSettings::default(),
        )
        .unwrap();
        autodiff::hybrid_model_lagrangian(&ctx, m, b, &weights(&p), &A, &model.hamiltonian, 0.25)
            .unwrap()
    };
    let first = at(&mol, basis);
    close(got[0], first.value, 2e-11);
    close(got[1], first.derivative, 2e-11);
    for h in [2e-4, 1e-4] {
        let (mp, bp) = displaced(&mol, basis, h);
        let (mm, bm) = displaced(&mol, basis, -h);
        close(
            got[3],
            (at(&mp, &bp).derivative - at(&mm, &bm).derivative) / (2. * h),
            2e-6,
        );
    }
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}
