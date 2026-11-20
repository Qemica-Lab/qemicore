//! Density-fitting error of the automatic auxiliary sets of
//! `qemicore_ints::autoaux`, against the exact four-index integrals and
//! against the vendored fitting sets.
//!
//! ```text
//! cargo run --release -p qemicore-ints --example autoaux_errors
//! ```
//!
//! For H2, LiH and H2O in STO-3G, 6-31G and cc-pVDZ it prints, per auxiliary
//! set: the number of auxiliary functions, the worst error of a single
//! fitted integral `(ij|kl)`, the summed error of the diagonal integrals
//! `(ij|ij)` (the one measure that cannot grow when a set is extended: the
//! fit is a projection in the Coulomb metric), and the error of the converged closed-shell
//! Hartree-Fock energy and of the MP2 correlation energy when the fitted
//! integrals replace the exact ones throughout (in the Fock build and in the
//! correlation energy alike). The self-consistent field here is a plain
//! Roothaan iteration written for this measurement, not the workspace's
//! driver: this crate sits below it.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::autoaux::{self, Options};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening, df};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// Converged closed-shell energies over a dense integral array: the
/// Hartree-Fock electronic energy and the MP2 correlation energy.
fn energies(
    ctx: &Ctx,
    h: &Matrix<f64>,
    s: &Matrix<f64>,
    eri: &[f64],
    occupied: usize,
) -> (f64, f64) {
    let n = h.rows();
    let x = linalg::sqrt_inv_sym(ctx, s, 1e-10).expect("orthogonalizer");
    let xt = x.transpose();
    let mut density: Matrix<f64> = Matrix::zeros(n, n);
    let mut energy = 0.0_f64;
    let mut orbitals: Matrix<f64> = Matrix::zeros(n, n);
    let mut levels = Vec::new();
    let mut converged = false;
    for _ in 0..500 {
        let mut fock = h.clone();
        for mu in 0..n {
            for nu in 0..n {
                let mut g = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        let d = density.get(la, si);
                        g += d
                            * (eri[((mu * n + nu) * n + la) * n + si]
                                - 0.5 * eri[((mu * n + la) * n + nu) * n + si]);
                    }
                }
                fock.set(mu, nu, fock.get(mu, nu) + g);
            }
        }
        let mut next = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                next += 0.5 * density.get(mu, nu) * (h.get(mu, nu) + fock.get(mu, nu));
            }
        }
        let transformed = xt.matmul(&fock).expect("xf").matmul(&x).expect("xfx");
        let mut symmetric: Matrix<f64> = Matrix::zeros(transformed.rows(), transformed.rows());
        for i in 0..transformed.rows() {
            for j in 0..transformed.rows() {
                symmetric.set(i, j, 0.5 * (transformed.get(i, j) + transformed.get(j, i)));
            }
        }
        let (values, vectors) = linalg::eigh(ctx, &symmetric).expect("eigh");
        orbitals = x.matmul(&vectors).expect("c");
        levels = values;
        let mut change = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let mut d = 0.0_f64;
                for i in 0..occupied {
                    d += 2.0 * orbitals.get(mu, i) * orbitals.get(nu, i);
                }
                change = change.max((d - density.get(mu, nu)).abs());
                density.set(mu, nu, d);
            }
        }
        let moved = (next - energy).abs();
        energy = next;
        if moved < 1e-12 && change < 1e-9 {
            converged = true;
            break;
        }
    }
    assert!(converged, "the Roothaan iteration did not converge");
    (energy, mp2_energy(eri, &orbitals, &levels, occupied))
}

/// Closed-shell MP2 correlation energy from a dense integral array.
fn mp2_energy(eri: &[f64], orbitals: &Matrix<f64>, levels: &[f64], occupied: usize) -> f64 {
    let n = orbitals.rows();
    // (ia|jb) by four quarter transformations.
    let m = orbitals.cols();
    let virt = m - occupied;
    let mut half = vec![0.0; occupied * n * n * n];
    for i in 0..occupied {
        for mu in 0..n {
            let c = orbitals.get(mu, i);
            for rest in 0..n * n * n {
                half[i * n * n * n + rest] += c * eri[mu * n * n * n + rest];
            }
        }
    }
    let mut ovnn = vec![0.0; occupied * virt * n * n];
    for i in 0..occupied {
        for a in 0..virt {
            for nu in 0..n {
                let c = orbitals.get(nu, occupied + a);
                for rest in 0..n * n {
                    ovnn[(i * virt + a) * n * n + rest] += c * half[(i * n + nu) * n * n + rest];
                }
            }
        }
    }
    let mut ovov = vec![0.0; occupied * virt * occupied * virt];
    for ia in 0..occupied * virt {
        for j in 0..occupied {
            for b in 0..virt {
                let mut value = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        value += orbitals.get(la, j)
                            * orbitals.get(si, occupied + b)
                            * ovnn[ia * n * n + la * n + si];
                    }
                }
                ovov[(ia * occupied + j) * virt + b] = value;
            }
        }
    }
    let mut mp2 = 0.0;
    for i in 0..occupied {
        for j in 0..occupied {
            for a in 0..virt {
                for b in 0..virt {
                    let iajb = ovov[((i * virt + a) * occupied + j) * virt + b];
                    let ibja = ovov[((i * virt + b) * occupied + j) * virt + a];
                    mp2 += iajb * (2.0 * iajb - ibja)
                        / (levels[i] + levels[j] - levels[occupied + a] - levels[occupied + b]);
                }
            }
        }
    }
    mp2
}

fn main() {
    let molecules = [
        (
            "H2",
            molecule(&[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.4])]),
        ),
        (
            "LiH",
            molecule(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.015])]),
        ),
        (
            "H2O",
            molecule(&[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.11]),
                ("H", [0.0, -1.43, 1.11]),
            ]),
        ),
    ];
    for (label, mol) in &molecules {
        for name in ["STO-3G", "6-31G", "cc-pVDZ"] {
            report(label, mol, name);
        }
    }
}

/// The table of one molecule in one orbital basis.
fn report(label: &str, mol: &Molecule, name: &str) {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let electrons: u32 = mol.atoms.iter().map(|a| a.z).sum();
    let occupied = (electrons / 2) as usize;
    let basis = BasisSet::build(name, mol).expect("basis");
    let n = basis.n_functions();
    let one = |operator| {
        engine
            .one_electron(&ctx, mol, &basis, operator, Derivative::Value)
            .expect("one-electron")
    };
    let s = one(OneElectronOperator::Overlap);
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core");
    let exact = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let (hf, mp2) = energies(&ctx, &h, &s, &exact, occupied);
    println!(
        "\n{label} / {name}: {n} functions, {electrons} electrons, E_HF(el) = {hf:.10}, \
         E_MP2(corr) = {mp2:.10}"
    );
    println!(
        "{:<34} {:>5} {:>6} {:>10} {:>10} {:>11} {:>11} {:>11}",
        "auxiliary set",
        "naux",
        "ratio",
        "max|d(ij|kl)|",
        "sum d(ij|ij)",
        "dE_HF",
        "dE_MP2c",
        "uEh/el"
    );
    let mut sets: Vec<(String, BasisSet)> = Vec::new();
    for exponent in 1..=7 {
        let threshold = 10.0_f64.powi(-exponent);
        let options = Options {
            threshold,
            ..Options::default()
        };
        let generated = autoaux::generate(&ctx, mol, &basis, &options).expect("generate");
        sets.push((format!("auto tau=1e-{exponent}"), generated.basis));
    }
    for (tag, options) in [
        ("auto small  (l_inc 0, eps 1e-4)", Options::small()),
        ("auto large  (l_inc 1, eps 1e-5)", Options::large()),
        ("auto vlarge (l_inc 1, eps 1e-6)", Options::very_large()),
    ] {
        let generated = autoaux::generate(&ctx, mol, &basis, &options).expect("generate");
        sets.push((tag.to_string(), generated.basis));
    }
    for tabulated in ["def2-universal-JKFIT", "cc-pVDZ-RIFIT"] {
        if let Ok(set) = BasisSet::build(tabulated, mol) {
            sets.push((tabulated.to_string(), set));
        }
    }
    for (tag, auxiliary) in &sets {
        let fitted = df::fit(&ctx, &basis, auxiliary).expect("fit");
        let n2 = n * n;
        let mut dense = vec![0.0; n2 * n2];
        let mut worst = 0.0_f64;
        let mut trace = 0.0_f64;
        for a in 0..n2 {
            for b in 0..n2 {
                let mut value = 0.0;
                for q in 0..fitted.naux {
                    value += fitted.b[q * n2 + a] * fitted.b[q * n2 + b];
                }
                dense[a * n2 + b] = value;
                worst = worst.max((value - exact[a * n2 + b]).abs());
                if a == b {
                    trace += exact[a * n2 + b] - value;
                }
            }
        }
        let (fitted_hf, fitted_mp2) = energies(&ctx, &h, &s, &dense, occupied);
        let total = (fitted_hf + fitted_mp2) - (hf + mp2);
        println!(
            "{:<34} {:>5} {:>6.2} {:>10.2e} {:>10.2e} {:>11.2e} {:>11.2e} {:>11.3}",
            tag,
            auxiliary.n_functions(),
            auxiliary.n_functions() as f64 / n as f64,
            worst,
            trace,
            fitted_hf - hf,
            fitted_mp2 - mp2,
            total * 1e6 / f64::from(electrons)
        );
    }
}
