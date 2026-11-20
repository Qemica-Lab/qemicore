//! General semilocal ECP integrals against one-time PySCF 2.13 fixtures.
//!
//! Every fixture carries the exact basis and ECP numbers PySCF used (def2-SVP
//! with the def2 ECPs, and cc-pVDZ-PP for the f-projector cases), so the
//! comparison is of integrals, not of data. See `fixtures/ecp_general/README.md`.
#![allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "the test RHF is dense index arithmetic, spelled out"
)]

use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::{
    Site,
    general::{self, Settings},
};
use qemicore_mol::{Atom, Molecule, Point};

/// One parsed fixture.
struct Fixture {
    name: String,
    mol: Molecule,
    basis: BasisSet,
    models: Vec<(usize, SemilocalEcp)>,
    ecp_cart: Vec<Vec<f64>>,
    rhf: Option<(usize, f64, f64)>,
}

impl Fixture {
    fn sites(&self) -> Vec<Site<'_>> {
        self.models
            .iter()
            .map(|(atom, potential)| Site {
                atom: *atom,
                potential,
            })
            .collect()
    }
}

fn parse(text: &str) -> Fixture {
    let mut lines = text.lines();
    let mut line = || lines.next().expect("fixture line");
    let name = line().strip_prefix("case ").unwrap().to_owned();
    let _version = line();
    let natoms: usize = line().strip_prefix("atoms ").unwrap().parse().unwrap();
    let mut atoms = Vec::new();
    for _ in 0..natoms {
        let v: Vec<&str> = line().split_whitespace().collect();
        let x: Vec<f64> = v[1..].iter().map(|t| t.parse().unwrap()).collect();
        atoms.push(Atom {
            z: v[0].parse().unwrap(),
            position: Point::bohr(x[0], x[1], x[2]),
        });
    }
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let nshells: usize = line().strip_prefix("shells ").unwrap().parse().unwrap();
    let mut shells = Vec::new();
    for _ in 0..nshells {
        let head: Vec<usize> = line()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let exps: Vec<f64> = line()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let coefs: Vec<f64> = line()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(exps.len(), head[2]);
        let atom = head[0];
        shells.push(
            Shell::new(
                u32::try_from(head[1]).unwrap(),
                exps,
                &coefs,
                mol.atoms[atom].position,
                atom,
            )
            .unwrap(),
        );
    }
    let nsites: usize = line().strip_prefix("sites ").unwrap().parse().unwrap();
    let mut models = Vec::new();
    let term = |l: &str| {
        let v: Vec<&str> = l.split_whitespace().collect();
        GaussianTerm::new(
            v[0].parse().unwrap(),
            v[1].parse().unwrap(),
            v[2].parse().unwrap(),
        )
        .unwrap()
    };
    for _ in 0..nsites {
        let head: Vec<u32> = line()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let nlocal: usize = line().strip_prefix("local ").unwrap().parse().unwrap();
        let local: Vec<_> = (0..nlocal).map(|_| term(line())).collect();
        let nch: usize = line().strip_prefix("channels ").unwrap().parse().unwrap();
        let mut channels = Vec::new();
        for _ in 0..nch {
            let h: Vec<usize> = line()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let terms: Vec<_> = (0..h[1]).map(|_| term(line())).collect();
            channels.push(ProjectorChannel::new(u32::try_from(h[0]).unwrap(), terms).unwrap());
        }
        let model =
            SemilocalEcp::new(LocalEcp::new(head[1], head[2], local).unwrap(), channels).unwrap();
        models.push((head[0] as usize, model));
    }
    let n: usize = line().strip_prefix("ecp_cart ").unwrap().parse().unwrap();
    let ecp_cart = (0..n)
        .map(|_| {
            line()
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect()
        })
        .collect();
    let rhf = lines
        .next()
        .and_then(|l| l.strip_prefix("rhf_sph "))
        .map(|l| {
            let v: Vec<&str> = l.split_whitespace().collect();
            (
                v[0].parse().unwrap(),
                v[1].parse().unwrap(),
                v[2].parse().unwrap(),
            )
        });
    Fixture {
        name,
        mol,
        basis: BasisSet {
            shells,
            name: "fixture".into(),
        },
        models,
        ecp_cart,
        rhf,
    }
}

macro_rules! fixture {
    ($name:literal) => {
        parse(include_str!(concat!(
            "fixtures/ecp_general/",
            $name,
            ".txt"
        )))
    };
}

fn all() -> Vec<Fixture> {
    vec![
        fixture!("hi_def2svp"),
        fixture!("agh_def2svp"),
        fixture!("xe_def2svp"),
        fixture!("auh_def2svp"),
        fixture!("pbh4_def2svp"),
        fixture!("agi_def2svp"),
        fixture!("hi_ccpvdzpp"),
        fixture!("agh_ccpvdzpp"),
    ]
}

fn compare(f: &Fixture) -> f64 {
    let ctx = Ctx::new();
    let got = general::run(&ctx, &f.mol, &f.basis, &f.sites(), Settings::default()).unwrap();
    let n = f.basis.n_functions();
    assert_eq!(n, f.ecp_cart.len(), "{}", f.name);
    let mut worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..=i {
            worst = worst.max((got.matrix.get(i, j) - f.ecp_cart[i][j]).abs());
        }
    }
    assert!(
        got.quadrature_change <= 1e-11,
        "{}: {}",
        f.name,
        got.quadrature_change
    );
    for q in &got.quadrature {
        eprintln!("  {q:?}");
    }
    assert_eq!(ctx.memory().used(), 0);
    worst
}

#[test]
fn def2_ecp_matrices_match_pyscf() {
    for f in all().iter().filter(|f| f.name.ends_with("def2svp")) {
        let worst = compare(f);
        eprintln!("{}: max |qemicore - PySCF| = {worst:e}", f.name);
        assert!(worst < 1e-10, "{}: {worst:e}", f.name);
    }
}

#[test]
fn f_projector_ecp_matrices_match_pyscf() {
    for f in all().iter().filter(|f| f.name.ends_with("ccpvdzpp")) {
        assert!(
            f.models
                .iter()
                .any(|(_, m)| m.channels().iter().any(|c| c.l() == 3))
        );
        let worst = compare(f);
        eprintln!("{}: max |qemicore - PySCF| = {worst:e}", f.name);
        assert!(worst < 1e-10, "{}: {worst:e}", f.name);
    }
}

/// The same shells as the fixture, as pure (spherical) functions.
fn spherical(basis: &BasisSet) -> BasisSet {
    BasisSet {
        shells: basis
            .shells
            .iter()
            .map(|s| Shell {
                pure: true,
                ..s.clone()
            })
            .collect(),
        name: "fixture-sph".into(),
    }
}

/// Small dense RHF with DIIS on a supplied valence core Hamiltonian; the
/// fixture energy is PySCF's RHF on the same basis/ECP (`rhf_sph`).
fn rhf_energy(f: &Fixture) -> (f64, f64) {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
    use qemicore_tensor::{dense::Matrix, linalg::eigh};
    let ctx = Ctx::new();
    let basis = spherical(&f.basis);
    let n = basis.n_functions();
    let terms = general::terms(&ctx, &f.mol, &basis, &f.sites(), Settings::default()).unwrap();
    let engine = MdEngine;
    let s = engine
        .one_electron(
            &ctx,
            &f.mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let t = engine
        .one_electron(
            &ctx,
            &f.mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let eri = engine
        .eri_dense(
            &ctx,
            &basis,
            Screening { threshold: 1e-14 },
            Derivative::Value,
        )
        .unwrap();
    let mut h = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h.set(i, j, t.get(i, j) + terms.hamiltonian.attraction.get(i, j));
        }
    }
    let nocc = terms.hamiltonian.occupation.alpha;
    assert_eq!(nocc, terms.hamiltonian.occupation.beta);
    // X = S^-1/2.
    let (w, u) = eigh(&ctx, &s).unwrap();
    let mut x = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += u.get(i, k) * u.get(j, k) / w[k].sqrt();
            }
            x.set(i, j, acc);
        }
    }
    let mul = |a: &Matrix<f64>, b: &Matrix<f64>| {
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for k in 0..n {
                let aik = a.get(i, k);
                if aik == 0.0 {
                    continue;
                }
                for j in 0..n {
                    c.set(i, j, c.get(i, j) + aik * b.get(k, j));
                }
            }
        }
        c
    };
    let transpose = |a: &Matrix<f64>| {
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c.set(i, j, a.get(j, i));
            }
        }
        c
    };
    let density = |fock: &Matrix<f64>| {
        let fp = mul(&transpose(&x), &mul(fock, &x));
        let mut sym = fp.clone();
        for i in 0..n {
            for j in 0..n {
                sym.set(i, j, 0.5 * (fp.get(i, j) + fp.get(j, i)));
            }
        }
        let (_, c) = eigh(&ctx, &sym).unwrap();
        let c = mul(&x, &c);
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..nocc {
                    acc += c.get(i, k) * c.get(j, k);
                }
                d.set(i, j, 2.0 * acc);
            }
        }
        d
    };
    let fock = |d: &Matrix<f64>| {
        let mut out = h.clone();
        for i in 0..n {
            for j in 0..=i {
                let mut acc = 0.0;
                for k in 0..n {
                    for l in 0..n {
                        let dkl = d.get(k, l);
                        acc += dkl
                            * (eri[((i * n + j) * n + k) * n + l]
                                - 0.5 * eri[((i * n + k) * n + j) * n + l]);
                    }
                }
                out.set(i, j, h.get(i, j) + acc);
                out.set(j, i, h.get(i, j) + acc);
            }
        }
        out
    };
    let energy = |d: &Matrix<f64>, fk: &Matrix<f64>| {
        let mut e = 0.0;
        for i in 0..n {
            for j in 0..n {
                e += 0.5 * d.get(i, j) * (h.get(i, j) + fk.get(i, j));
            }
        }
        e + terms.hamiltonian.nuclear_repulsion
    };
    let mut d = density(&h);
    let mut history: Vec<(Matrix<f64>, Vec<f64>)> = Vec::new();
    let mut last = 0.0;
    for _ in 0..200 {
        let fk = fock(&d);
        let e = energy(&d, &fk);
        // Orthogonal-basis commutator error.
        let fds = mul(&fk, &mul(&d, &s));
        let mut err = Vec::with_capacity(n * n);
        let comm = mul(&transpose(&x), &mul(&fds, &x));
        let comm_t = transpose(&comm);
        for i in 0..n {
            for j in 0..n {
                err.push(comm.get(i, j) - comm_t.get(i, j));
            }
        }
        let norm = err.iter().map(|v| v * v).sum::<f64>().sqrt();
        if (e - last).abs() < 1e-12 && norm < 1e-9 {
            return (e, terms.hamiltonian.nuclear_repulsion);
        }
        last = e;
        history.push((fk, err));
        if history.len() > 8 {
            history.remove(0);
        }
        // DIIS extrapolation.
        let m = history.len();
        let mut a = vec![vec![0.0; m + 1]; m + 1];
        for i in 0..m {
            for j in 0..m {
                a[i][j] = history[i]
                    .1
                    .iter()
                    .zip(&history[j].1)
                    .map(|(p, q)| p * q)
                    .sum();
            }
            a[i][m] = -1.0;
            a[m][i] = -1.0;
        }
        let mut b = vec![0.0; m + 1];
        b[m] = -1.0;
        // Gaussian elimination with partial pivoting.
        for col in 0..=m {
            let pivot = (col..=m)
                .max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))
                .unwrap();
            a.swap(col, pivot);
            b.swap(col, pivot);
            for row in col + 1..=m {
                let factor = a[row][col] / a[col][col];
                for k in col..=m {
                    a[row][k] -= factor * a[col][k];
                }
                b[row] -= factor * b[col];
            }
        }
        let mut c = vec![0.0; m + 1];
        for row in (0..=m).rev() {
            let mut acc = b[row];
            for k in row + 1..=m {
                acc -= a[row][k] * c[k];
            }
            c[row] = acc / a[row][row];
        }
        let mut extrapolated = Matrix::zeros(n, n);
        for (k, (fk, _)) in history.iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    extrapolated.set(i, j, extrapolated.get(i, j) + c[k] * fk.get(i, j));
                }
            }
        }
        d = density(&extrapolated);
    }
    panic!("{}: test RHF did not converge", f.name);
}

fn check_rhf(f: &Fixture) {
    let (nao, want, nuc) = f.rhf.unwrap();
    assert_eq!(spherical(&f.basis).n_functions(), nao);
    let (got, repulsion) = rhf_energy(f);
    eprintln!(
        "{}: E(RHF) qemicore {got:.12} PySCF {want:.12} diff {:e}",
        f.name,
        got - want
    );
    assert!(
        (repulsion - nuc).abs() < 1e-10,
        "{}: {repulsion} vs {nuc}",
        f.name
    );
    assert!((got - want).abs() < 1e-8, "{}: {got} vs {want}", f.name);
}

macro_rules! rhf_test {
    ($test:ident, $name:literal) => {
        #[test]
        fn $test() {
            check_rhf(&fixture!($name));
        }
    };
}

rhf_test!(rhf_hi_def2svp_matches_pyscf, "hi_def2svp");
rhf_test!(rhf_agh_def2svp_matches_pyscf, "agh_def2svp");
rhf_test!(rhf_xe_def2svp_matches_pyscf, "xe_def2svp");
rhf_test!(rhf_auh_def2svp_matches_pyscf, "auh_def2svp");
rhf_test!(rhf_pbh4_def2svp_matches_pyscf, "pbh4_def2svp");
rhf_test!(rhf_agi_def2svp_matches_pyscf, "agi_def2svp");
rhf_test!(rhf_hi_ccpvdzpp_matches_pyscf, "hi_ccpvdzpp");
rhf_test!(rhf_agh_ccpvdzpp_matches_pyscf, "agh_ccpvdzpp");

#[test]
fn spherical_matrices_are_the_cartesian_ones_transformed() {
    let f = fixture!("agh_ccpvdzpp");
    let ctx = Ctx::new();
    let cart = general::run(&ctx, &f.mol, &f.basis, &f.sites(), Settings::default()).unwrap();
    let sph_basis = spherical(&f.basis);
    let sph = general::run(&ctx, &f.mol, &sph_basis, &f.sites(), Settings::default()).unwrap();
    let (co, so) = (f.basis.shell_offsets(), sph_basis.shell_offsets());
    let mut worst: f64 = 0.0;
    for (a, sa) in sph_basis.shells.iter().enumerate() {
        let ta = sa.transform();
        for (b, sb) in sph_basis.shells.iter().enumerate() {
            let tb = sb.transform();
            for p in 0..sa.size() {
                for q in 0..sb.size() {
                    let mut acc = 0.0;
                    for i in 0..sa.cart_size() {
                        for j in 0..sb.cart_size() {
                            acc += ta[i * sa.size() + p]
                                * tb[j * sb.size() + q]
                                * cart.matrix.get(co[a] + i, co[b] + j);
                        }
                    }
                    worst = worst.max((acc - sph.matrix.get(so[a] + p, so[b] + q)).abs());
                }
            }
        }
    }
    assert!(worst < 1e-12, "{worst:e}");
}

#[test]
fn results_are_bitwise_identical_across_thread_counts() {
    let f = fixture!("pbh4_def2svp");
    let bits = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let out = general::run(
                &Ctx::new(),
                &f.mol,
                &f.basis,
                &f.sites(),
                Settings::default(),
            )
            .unwrap();
            out.matrix
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        })
    };
    let one = bits(1);
    for threads in [2, 3, 4] {
        assert_eq!(bits(threads), one, "{threads} threads");
    }
}

#[test]
fn directional_derivatives_match_central_differences() {
    let f = fixture!("agi_def2svp");
    let ctx = Ctx::new();
    let direction = [[0.3, -0.2, 0.5], [-0.4, 0.1, 0.2]];
    let got = general::directional_terms(
        &ctx,
        &f.mol,
        &f.basis,
        &f.sites(),
        &direction,
        Settings::default(),
    )
    .unwrap();
    let step = 1e-4;
    let shifted = |t: f64| {
        let mut mol = f.mol.clone();
        let mut basis = f.basis.clone();
        for (atom, seed) in mol.atoms.iter_mut().zip(&direction) {
            atom.position.x += t * seed[0];
            atom.position.y += t * seed[1];
            atom.position.z += t * seed[2];
        }
        for shell in &mut basis.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        let sites = f.sites();
        general::terms(&ctx, &mol, &basis, &sites, Settings::default()).unwrap()
    };
    let (plus, minus) = (shifted(step), shifted(-step));
    let value = general::terms(&ctx, &f.mol, &f.basis, &f.sites(), Settings::default()).unwrap();
    let n = f.basis.n_functions();
    let mut worst: f64 = 0.0;
    let mut value_worst: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let fd = (plus.hamiltonian.attraction.get(i, j)
                - minus.hamiltonian.attraction.get(i, j))
                / (2.0 * step);
            worst = worst.max((got.hamiltonian.attraction_derivative.get(i, j) - fd).abs());
            value_worst = value_worst.max(
                (got.hamiltonian.hamiltonian.attraction.get(i, j)
                    - value.hamiltonian.attraction.get(i, j))
                .abs(),
            );
        }
    }
    let fd =
        (plus.hamiltonian.nuclear_repulsion - minus.hamiltonian.nuclear_repulsion) / (2.0 * step);
    assert!((got.hamiltonian.nuclear_repulsion_derivative - fd).abs() < 1e-7);
    assert!(value_worst < 1e-12, "{value_worst:e}");
    eprintln!("AgI derivative vs central difference: {worst:e}");
    assert!(worst < 2e-8, "derivative vs FD {worst:e}");
    for q in &got.quadrature {
        assert!(q.derivative_change <= Settings::default().tolerance);
    }
    // Rigid translation leaves every element unchanged.
    let rigid = general::directional_terms(
        &ctx,
        &f.mol,
        &f.basis,
        &f.sites(),
        &[[0.2, -0.3, 0.4]; 2],
        Settings::default(),
    )
    .unwrap();
    let drift = rigid
        .hamiltonian
        .attraction_derivative
        .as_slice()
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(drift < 1e-9, "translation drift {drift:e}");
}
