//! Independent native J/K and contraction checks for explicit model response.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
    autodiff::{
        self,
        response::{self, model},
        stationary::Weights,
    },
    relativistic::{
        ecp,
        semilocal::{
            self,
            analytic::{self, extended},
        },
    },
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

const D: [[f64; 3]; 2] = [[0.2, -0.1, 0.3], [-0.4, 0.2, 0.1]];
fn fixture(spd: bool, pure: bool) -> (Molecule, BasisSet, SemilocalEcp) {
    let m = Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0.1, -0.2, 0.3)).unwrap(),
            Atom::new("H", Point::bohr(1.3, 0.4, -0.5)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let labels = if spd {
        vec![(0, 0), (1, 1), (2, 0)]
    } else {
        vec![(0, 0), (0, 1)]
    };
    let b = BasisSet {
        name: "model response fixture".into(),
        shells: labels
            .into_iter()
            .map(|(l, atom)| {
                let mut s = Shell::new(
                    l,
                    vec![0.8, 0.35],
                    &[0.7, -0.2],
                    m.atoms[atom].position,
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
    (m, b, model)
}
fn env() -> extended::Envelope {
    extended::Envelope {
        exponent_ratio: 64,
        scaled_displacement: 8,
    }
}
fn densities(n: usize) -> [Matrix<f64>; 2] {
    let mut p = [Matrix::identity(n), Matrix::square(n)];
    p[0].set(0, 1, 0.2);
    p[0].set(1, 0, 0.2);
    p[1].set(0, 0, 0.3);
    p[1].set(0, 1, -0.1);
    p[1].set(1, 0, -0.1);
    p
}
fn terms(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[semilocal::Site<'_>],
    env: extended::Envelope,
    d: &[[f64; 3]],
) -> ecp::LocalDirectionalTerms {
    extended::directional_terms_on_finest_mesh(
        ctx,
        m,
        b,
        sites,
        d,
        env,
        analytic::DirectionalSettings::default(),
    )
    .unwrap()
    .hamiltonian
}
fn moved(m: &Molecule, b: &BasisSet, h: f64) -> (Molecule, BasisSet) {
    let mut m = m.clone();
    let mut b = b.clone();
    for (a, d) in m.atoms.iter_mut().zip(D) {
        a.position.x += h * d[0];
        a.position.y += h * d[1];
        a.position.z += h * d[2];
    }
    for s in &mut b.shells {
        s.center = m.atoms[s.atom].position;
    }
    (m, b)
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() <= tol, "{a:e} != {b:e}, tolerance {tol:e}");
    }
}
fn matrices<'a>(t: &'a model::Terms<'_, 2>) -> [&'a Matrix<f64>; 8] {
    [
        &t.overlap,
        &t.core,
        &t.fock[0],
        &t.fock[1],
        &t.overlap_derivative,
        &t.core_derivative,
        &t.fock_derivative[0],
        &t.fock_derivative[1],
    ]
}
fn bits(t: &model::Terms<'_, 2>) -> Vec<u64> {
    let mut bits: Vec<_> = matrices(t)
        .into_iter()
        .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
        .collect();
    bits.extend([
        t.nuclear.value.to_bits(),
        t.nuclear.derivative.to_bits(),
        t.exact_exchange.to_bits(),
    ]);
    bits
}
// Dense ordinary-value J/K is independent of the dual quartet digest.
fn values(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    p: [&Matrix<f64>; 2],
    v: &Matrix<f64>,
    x: f64,
) -> [Matrix<f64>; 4] {
    let one = |op| {
        MdEngine
            .one_electron(ctx, m, b, op, Derivative::Value)
            .unwrap()
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic).axpy(1., v).unwrap();
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(ctx, b, Screening { threshold: 0. }, Derivative::Value)
            .unwrap(),
    );
    let (ja, ka) = eri.build_jk(ctx, p[0]).unwrap();
    let (jb, kb) = eri.build_jk(ctx, p[1]).unwrap();
    let j = ja.axpy(1., &jb).unwrap();
    let fa = h.axpy(1., &j).unwrap().axpy(-x, &ka).unwrap();
    let fb = h.axpy(1., &j).unwrap().axpy(-x, &kb).unwrap();
    [s, h, fa, fb]
}
fn check(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    sites: &[semilocal::Site<'_>],
    env: extended::Envelope,
) {
    let p = densities(b.n_functions());
    let t = terms(ctx, m, b, sites, env, &D);
    // The displaced model terms depend on the geometry alone, so each is built
    // once and shared by every exchange fraction below.
    let displaced = [1e-5, 5e-6].map(|step| {
        [step, -step].map(|h| {
            let (m, b) = moved(m, b, h);
            let v = terms(ctx, &m, &b, sites, env, &[[0.; 3]; 2]);
            (m, b, v)
        })
    });
    for x in [0., 0.23, 1.] {
        let got = model::assemble_hybrid(ctx, m, b, [&p[0], &p[1]], &D, &t, x).unwrap();
        assert_eq!(got.exact_exchange.to_bits(), x.to_bits());
        let base = values(ctx, m, b, [&p[0], &p[1]], &t.hamiltonian.attraction, x);
        for (got, want) in matrices(&got)[..4].iter().zip(&base) {
            near(got, want, 3e-11);
        }
        for (step, [plus, minus]) in [1e-5, 5e-6].into_iter().zip(&displaced) {
            let at = |(m, b, v): &(Molecule, BasisSet, ecp::LocalDirectionalTerms)| {
                (
                    values(ctx, m, b, [&p[0], &p[1]], &v.hamiltonian.attraction, x),
                    v.hamiltonian.nuclear_repulsion,
                )
            };
            let (plus, ip) = at(plus);
            let (minus, im) = at(minus);
            for (i, derivative) in matrices(&got)[4..].iter().enumerate() {
                let fd = Matrix::from_col_major(
                    b.n_functions(),
                    b.n_functions(),
                    plus[i]
                        .as_slice()
                        .iter()
                        .zip(minus[i].as_slice())
                        .map(|(a, b)| (a - b) / (2. * step))
                        .collect(),
                )
                .unwrap();
                near(derivative, &fd, 2e-7);
            }
            assert!((got.nuclear.derivative - (ip - im) / (2. * step)).abs() < 2e-7);
        }
    }
}

#[test]
fn cartesian_and_pure_spd_match_independent_native_jk_and_two_step_derivatives() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        let (m, b, ecp) = fixture(true, pure);
        check(
            &ctx,
            &m,
            &b,
            &[semilocal::Site {
                atom: 0,
                potential: &ecp,
            }],
            env(),
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}
#[test]
fn bundled_paired_nah_matches_independent_native_jk_and_two_step_derivatives() {
    let ctx = Ctx::new();
    let m = qemicore_mol::io::parse(
        "Na 0 0 0\nH 1.85 0.1 -0.05",
        qemicore_mol::io::Format::Xyz,
        0,
        1,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| semilocal::Site { atom, potential })
        .collect();
    check(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites,
        extended::Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
    );
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fock_values_and_tangents_reconstruct_the_verified_model_lagrangian() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(true, true);
    let p = densities(b.n_functions());
    let w = Matrix::identity(b.n_functions());
    let t = terms(
        &ctx,
        &m,
        &b,
        &[semilocal::Site {
            atom: 0,
            potential: &ecp,
        }],
        env(),
        &D,
    );
    let trace = |a: &Matrix<f64>, b: &Matrix<f64>| {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    let total = p[0].axpy(1., &p[1]).unwrap();
    let rhf = model::assemble_rhf(&ctx, &m, &b, &total, &D, &t).unwrap();
    let want = autodiff::rhf_model_lagrangian(&ctx, &m, &b, &total, &w, &D, &t).unwrap();
    for (s, h, f, ion, want) in [
        (
            &rhf.overlap,
            &rhf.core,
            &rhf.fock[0],
            rhf.nuclear.value,
            want.value,
        ),
        (
            &rhf.overlap_derivative,
            &rhf.core_derivative,
            &rhf.fock_derivative[0],
            rhf.nuclear.derivative,
            want.derivative,
        ),
    ] {
        let reconstructed = ion - trace(&w, s) + 0.5 * trace(&total, &h.axpy(1., f).unwrap());
        assert!((reconstructed - want).abs() < 3e-11);
    }
    for x in [0., 0.25, 1.] {
        let got = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, x).unwrap();
        let want = autodiff::hybrid_model_lagrangian(
            &ctx,
            &m,
            &b,
            &Weights {
                alpha: &p[0],
                beta: &p[1],
                weighted: &w,
            },
            &D,
            &t,
            x,
        )
        .unwrap();
        for (s, h, f, ion, want) in [
            (
                &got.overlap,
                &got.core,
                &got.fock,
                got.nuclear.value,
                want.value,
            ),
            (
                &got.overlap_derivative,
                &got.core_derivative,
                &got.fock_derivative,
                got.nuclear.derivative,
                want.derivative,
            ),
        ] {
            let reconstructed = ion - trace(&w, s)
                + p.iter()
                    .zip(f)
                    .map(|(p, f)| 0.5 * trace(p, &h.axpy(1., f).unwrap()))
                    .sum::<f64>();
            assert!((reconstructed - want).abs() < 3e-11);
        }
    }
}

#[test]
fn all_electron_rhf_uhf_hybrid_limits_preserve_values_and_derivatives() {
    let ctx = Ctx::new();
    let (m, b, _) = fixture(false, false);
    let p = densities(b.n_functions());
    let t = ecp::local_directional_terms(&ctx, &m, &b, &[], &D).unwrap();
    let total = p[0].axpy(1., &p[0]).unwrap();
    let rhf = model::assemble_rhf(&ctx, &m, &b, &total, &D, &t).unwrap();
    let ordinary = response::assemble(&ctx, &m, &b, &total, &D).unwrap();
    for (a, b) in [
        &rhf.overlap,
        &rhf.core,
        &rhf.fock[0],
        &rhf.overlap_derivative,
        &rhf.core_derivative,
        &rhf.fock_derivative[0],
    ]
    .into_iter()
    .zip([
        &ordinary.overlap,
        &ordinary.core,
        &ordinary.fock,
        &ordinary.overlap_derivative,
        &ordinary.core_derivative,
        &ordinary.fock_derivative,
    ]) {
        near(a, b, 2e-12);
    }
    let closed = model::assemble_uhf(&ctx, &m, &b, [&p[0], &p[0]], &D, &t).unwrap();
    for spin in 0..2 {
        near(&closed.fock[spin], &rhf.fock[0], 2e-12);
        near(
            &closed.fock_derivative[spin],
            &rhf.fock_derivative[0],
            2e-12,
        );
    }
    for x in [0., 0.25, 1.] {
        let got = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, x).unwrap();
        let want =
            response::unrestricted::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, x).unwrap();
        for (a, b) in matrices(&got).into_iter().zip([
            &want.overlap,
            &want.core,
            &want.fock[0],
            &want.fock[1],
            &want.overlap_derivative,
            &want.core_derivative,
            &want.fock_derivative[0],
            &want.fock_derivative[1],
        ]) {
            near(a, b, 2e-12);
        }
        assert!((got.nuclear.value - want.nuclear.value).abs() < 2e-12);
        assert!((got.nuclear.derivative - want.nuclear.derivative).abs() < 2e-12);
    }
}

#[test]
fn spin_exchange_seed_covariance_and_worker_bits_hold_for_the_model() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(false, false);
    let p = densities(b.n_functions());
    let zero = Matrix::square(b.n_functions());
    let sites = [semilocal::Site {
        atom: 0,
        potential: &ecp,
    }];
    let t = terms(&ctx, &m, &b, &sites, env(), &D);
    for beta in [&p[0], &p[1], &zero] {
        let none = model::assemble_hybrid(&ctx, &m, &b, [&p[0], beta], &D, &t, 0.).unwrap();
        let full = model::assemble_uhf(&ctx, &m, &b, [&p[0], beta], &D, &t).unwrap();
        let unit = model::assemble_hybrid(&ctx, &m, &b, [&p[0], beta], &D, &t, 1.).unwrap();
        assert_eq!(bits(&full), bits(&unit));
        for x in [0.25, 0.73] {
            let got = model::assemble_hybrid(&ctx, &m, &b, [&p[0], beta], &D, &t, x).unwrap();
            let swapped = model::assemble_hybrid(&ctx, &m, &b, [beta, &p[0]], &D, &t, x).unwrap();
            for spin in 0..2 {
                near(&got.fock[spin], &swapped.fock[1 - spin], 0.);
                near(
                    &got.fock_derivative[spin],
                    &swapped.fock_derivative[1 - spin],
                    0.,
                );
                near(
                    &got.fock[spin],
                    &none.fock[spin]
                        .axpy(x, &full.fock[spin].axpy(-1., &none.fock[spin]).unwrap())
                        .unwrap(),
                    2e-12,
                );
            }
        }
    }
    let baseline = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, 0.25).unwrap();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| {
            model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, 0.25).unwrap()
        });
        assert_eq!(bits(&got), bits(&baseline));
    }
    for (d, scale) in [
        (D.map(|d| d.map(|x| -0.5 * x)), -0.5),
        ([[0.2, -0.1, 0.3]; 2], 0.),
        ([[0.; 3]; 2], 0.),
    ] {
        let t = terms(&ctx, &m, &b, &sites, env(), &d);
        let got = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &d, &t, 0.25).unwrap();
        for (a, b) in matrices(&got)[4..].iter().zip(&matrices(&baseline)[4..]) {
            for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
                assert!((a - scale * b).abs() < 2e-12);
            }
        }
    }
}

#[test]
fn supplied_attraction_and_ions_enter_once_without_all_electron_leakage() {
    let ctx = Ctx::new();
    let (m, b, ecp) = fixture(false, false);
    let p = densities(b.n_functions());
    let mut t = terms(
        &ctx,
        &m,
        &b,
        &[semilocal::Site {
            atom: 0,
            potential: &ecp,
        }],
        env(),
        &D,
    );
    let base = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, 0.25).unwrap();
    for mat in [&mut t.hamiltonian.attraction, &mut t.attraction_derivative] {
        mat.set(0, 1, mat.get(0, 1) + 0.3);
        mat.set(1, 0, mat.get(1, 0) + 0.3);
    }
    t.hamiltonian.nuclear_repulsion += 0.7;
    t.nuclear_repulsion_derivative -= 0.2;
    let got = model::assemble_hybrid(&ctx, &m, &b, [&p[0], &p[1]], &D, &t, 0.25).unwrap();
    for (i, (a, b)) in matrices(&got).iter().zip(matrices(&base)).enumerate() {
        for row in 0..a.rows() {
            for col in 0..a.cols() {
                let delta = if i % 4 != 0 && row != col { 0.3 } else { 0. };
                assert!((a.get(row, col) - b.get(row, col) - delta).abs() < 2e-12);
            }
        }
    }
    assert!((got.nuclear.value - base.nuclear.value - 0.7).abs() < 2e-15);
    assert!((got.nuclear.derivative - base.nuclear.derivative + 0.2).abs() < 2e-15);
}

#[path = "ecp_response/guards.rs"]
mod guards;
