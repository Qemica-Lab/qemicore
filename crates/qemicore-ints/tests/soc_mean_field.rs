//! Two-electron spin–orbit integrals and the spin–orbit mean field against
//! PySCF, and against identities that share none of their arithmetic.
//!
//! * **PySCF 2.13 (libcint)**, generated once (`fixtures/SOC.md`): every
//!   `int2e_p1vxp1` element for water in STO-3G, two non-symmetric four-index
//!   weightings of every component for an `spd` basis (Cartesian and pure),
//!   and the one-electron, Coulomb, exchange and total SOMF matrices — full
//!   and one-centre — for a fixed non-trivial symmetric density, built with
//!   PySCF's own `get_jk` contraction strings.
//! * **Tight-charge limit**: with a unit-normalised `s` function of exponent
//!   `4·10⁷` at a point `C` in the ket pair, `(μν|ss)_k` is the one-electron
//!   PSO integral at `C` ([`magnetic::paramagnetic_spin_orbit`]) to the
//!   finite size of that charge — the sign and the factor of the definition,
//!   checked against an independent kernel.
//! * **Symmetry**: antisymmetric bra, symmetric ket, from evaluations that
//!   never see each other.
//! * **Contraction**: the mean field equals `J` and `K` contracted from the
//!   stored integrals by explicit loops.
//! * **Determinism** at one and three threads, bit for bit.

// Generated numbers, one matrix per line; formatting it would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/soc_pyscf.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::magnetic;
use qemicore_ints::relativistic::soc::{
    self, OutOfScope,
    mean_field::{self, Approximation, MeanField},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

fn system(spec: &fixture::System) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        spec.atoms
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let shells = spec
        .shells
        .iter()
        .map(|s| {
            let p = spec.atoms[s.atom].1;
            let centre = Point::bohr(p[0], p[1], p[2]);
            let build = if spec.pure {
                Shell::new_pure
            } else {
                Shell::new
            };
            build(s.l, s.exponents.to_vec(), s.coefficients, centre, s.atom).unwrap()
        })
        .collect();
    (
        mol,
        BasisSet {
            shells,
            name: "soc fixture".into(),
        },
    )
}

/// The fixture's density: `0.3 cos(0.2 + 0.4(i + j)) + 0.5 cos(0.9 i) cos(0.9 j) + 0.2 δ_ij`.
fn density(n: usize) -> Matrix<f64> {
    let mut d = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (fi, fj) = (i as f64, j as f64);
            let value = 0.3 * (0.2 + 0.4 * (fi + fj)).cos()
                + 0.5 * (0.9 * fi).cos() * (0.9 * fj).cos()
                + if i == j { 0.2 } else { 0.0 };
            d.set(i, j, value);
        }
    }
    d
}

fn probes(t: &[f64], n: usize) -> [f64; 2] {
    let mut acc = [0.0; 2];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let (a, b, c, d) = (i as f64, j as f64, k as f64, l as f64);
                    let v = t[((i * n + j) * n + k) * n + l];
                    acc[0] += (1.0 + 0.7 * a + 1.9 * b - 0.4 * c + 1.3 * d).sin() * v;
                    acc[1] += (0.3 + 1.1 * a - 0.6 * b + 0.8 * c + 0.5 * d).cos() * v;
                }
            }
        }
    }
    acc
}

fn matrices(field: &MeanField, prefix: &str) -> Vec<(String, Matrix<f64>)> {
    let mut out = Vec::new();
    let parts: [(&str, &[Matrix<f64>; 3]); 4] = [
        ("one_electron", &field.one_electron),
        ("coulomb", &field.coulomb),
        ("exchange", &field.exchange),
        ("total", &field.total),
    ];
    for (name, triple) in parts {
        for (axis, m) in ["x", "y", "z"].iter().zip(triple) {
            out.push((format!("{prefix}{name}.{axis}"), m.clone()));
        }
    }
    out
}

fn agrees_with_pyscf(spec: &fixture::System) {
    let ctx = Ctx::new();
    let (mol, basis) = system(spec);
    let n = basis.n_functions();
    let tensor = mean_field::integrals(&ctx, &basis).unwrap();
    let mut worst = 0.0_f64;
    for (k, reference) in spec.eri.iter().enumerate() {
        assert_eq!(reference.len(), n.pow(4));
        for (index, (ours, theirs)) in tensor[k].iter().zip(reference.iter()).enumerate() {
            let d = (ours - theirs).abs();
            worst = worst.max(d);
            assert!(
                d < 1e-11,
                "component {k} element {index}: {ours} vs PySCF {theirs}"
            );
        }
    }
    for (k, reference) in spec.eri_probes.iter().enumerate() {
        let got = probes(&tensor[k], n);
        for (g, r) in got.iter().zip(reference) {
            let d = (g - r).abs() / r.abs().max(1.0);
            worst = worst.max(d);
            assert!(d < 1e-11, "component {k} probe: {g} vs PySCF {r}");
        }
    }
    let d = density(n);
    let full = mean_field::run(&ctx, &mol, &basis, &d, Approximation::Full).unwrap();
    let local = mean_field::run(&ctx, &mol, &basis, &d, Approximation::OneCentre).unwrap();
    let mut ours = matrices(&full, "");
    ours.extend(
        matrices(&local, "one_centre.")
            .into_iter()
            .filter(|(key, _)| !key.starts_with("one_centre.one_electron")),
    );
    assert_eq!(ours.len(), spec.matrices.len());
    for (key, m) in &ours {
        let (_, reference) = spec
            .matrices
            .iter()
            .find(|(k, _)| k == key)
            .unwrap_or_else(|| panic!("{key} missing from the fixture"));
        for i in 0..n {
            for j in 0..n {
                let d = (m.get(i, j) - reference[i * n + j]).abs();
                worst = worst.max(d);
                assert!(
                    d < 1e-11,
                    "{key}[{i},{j}]: {} vs PySCF {}",
                    m.get(i, j),
                    reference[i * n + j]
                );
            }
        }
    }
    eprintln!("largest deviation from PySCF: {worst:.1e}");
}

#[test]
fn water_sto3g_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_STO3G);
}

#[test]
fn cartesian_spd_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_SPD_CARTESIAN);
}

#[test]
fn pure_spd_matches_pyscf() {
    agrees_with_pyscf(&fixture::WATER_SPD_PURE);
}

#[test]
fn integrals_are_antisymmetric_in_the_bra_and_symmetric_in_the_ket() {
    let ctx = Ctx::new();
    for spec in [&fixture::WATER_SPD_CARTESIAN, &fixture::WATER_SPD_PURE] {
        let (_, basis) = system(spec);
        let n = basis.n_functions();
        let tensor = mean_field::integrals(&ctx, &basis).unwrap();
        let at =
            |t: &[f64], a: usize, b: usize, c: usize, d: usize| t[((a * n + b) * n + c) * n + d];
        for t in &tensor {
            let scale = t.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(scale > 0.1, "a trivially small tensor proves nothing");
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        for d in 0..n {
                            let v = at(t, a, b, c, d);
                            assert!((v + at(t, b, a, c, d)).abs() < 1e-12 * scale);
                            assert!((v - at(t, a, b, d, c)).abs() < 1e-12 * scale);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_tight_unit_charge_in_the_ket_is_the_one_electron_pso_operator() {
    let ctx = Ctx::new();
    let site = [0.4, 0.1, -0.3];
    for spec in [&fixture::WATER_SPD_CARTESIAN, &fixture::WATER_SPD_PURE] {
        let (_, mut basis) = system(spec);
        let n = basis.n_functions();
        let pso = magnetic::paramagnetic_spin_orbit(&ctx, &basis, site).unwrap();
        basis.shells.push(
            Shell::new(
                0,
                vec![4.0e7],
                &[1.0],
                Point::bohr(site[0], site[1], site[2]),
                3,
            )
            .unwrap(),
        );
        let m = n + 1;
        let tensor = mean_field::integrals(&ctx, &basis).unwrap();
        for (k, p) in pso.iter().enumerate() {
            let scale = p.max_abs();
            for a in 0..n {
                for b in 0..n {
                    let limit = tensor[k][((a * m + b) * m + n) * m + n];
                    assert!(
                        (limit - p.get(a, b)).abs() < 1e-6 * scale,
                        "component {k} [{a},{b}]: {limit} vs PSO {}",
                        p.get(a, b)
                    );
                }
            }
        }
    }
}

#[test]
fn the_mean_field_is_the_contraction_of_the_stored_integrals() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_SPD_PURE);
    let n = basis.n_functions();
    let d = density(n);
    let tensor = mean_field::integrals(&ctx, &basis).unwrap();
    let field = mean_field::run(&ctx, &mol, &basis, &d, Approximation::Full).unwrap();
    let one = soc::breit_pauli_one_electron(&ctx, &mol, &basis).unwrap();
    for k in 0..3 {
        let t = &tensor[k];
        let at = |a: usize, b: usize, c: usize, e: usize| t[((a * n + b) * n + c) * n + e];
        for p in 0..n {
            for q in 0..n {
                let (mut j, mut x) = (0.0, 0.0);
                for r in 0..n {
                    for s in 0..n {
                        j += at(p, q, r, s) * d.get(s, r);
                        x += at(p, r, s, q) * d.get(r, s) + at(r, q, p, s) * d.get(s, r);
                    }
                }
                let z = one[k].get(p, q) - j + 1.5 * x;
                assert!((field.coulomb[k].get(p, q) - j).abs() < 1e-12);
                assert!((field.exchange[k].get(p, q) - x).abs() < 1e-12);
                assert!((field.total[k].get(p, q) - z).abs() < 1e-12);
            }
        }
    }
    // Every quartet with the ket's λ ↔ σ symmetry: n_s² · n_s(n_s + 1)/2.
    let ns = basis.shells.len();
    assert_eq!(field.quartets, ns * ns * ns * (ns + 1) / 2);
}

#[test]
fn the_coulomb_term_screens_the_nuclear_charge() {
    // A positive-definite density (the fixture's is not) of two electrons on
    // oxygen's 1s-like function: J reduces the one-electron operator on
    // oxygen's p block.
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_STO3G);
    let n = basis.n_functions();
    let mut d = Matrix::zeros(n, n);
    d.set(0, 0, 2.0);
    let field = mean_field::run(&ctx, &mol, &basis, &d, Approximation::Full).unwrap();
    // O p functions are 2, 3, 4 (x, y, z): L_z couples px and py.
    let (bare, screened) = (field.one_electron[2].get(2, 3), field.total[2].get(2, 3));
    assert!(bare.abs() > 1.0, "{bare}");
    assert!(
        screened.abs() < bare.abs() && screened * bare > 0.0,
        "{bare} -> {screened}"
    );
}

#[test]
fn results_are_the_same_bits_on_any_number_of_threads() {
    let (mol, basis) = system(&fixture::WATER_SPD_PURE);
    let d = density(basis.n_functions());
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let mut bits = Vec::new();
                for approximation in [Approximation::Full, Approximation::OneCentre] {
                    let field = mean_field::run(&ctx, &mol, &basis, &d, approximation).unwrap();
                    for m in field.total.iter().chain(&field.exchange) {
                        bits.extend(m.as_slice().iter().map(|v| v.to_bits()));
                    }
                }
                for t in mean_field::integrals(&ctx, &basis).unwrap() {
                    bits.extend(t.iter().map(|v| v.to_bits()));
                }
                bits
            })
    };
    assert_eq!(run(1), run(3));
}

#[test]
fn malformed_densities_and_out_of_scope_requests_are_refused() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_STO3G);
    let n = basis.n_functions();
    let refused = |d: &Matrix<f64>| {
        matches!(
            mean_field::run(&ctx, &mol, &basis, d, Approximation::Full),
            Err(QError::InvalidInput { .. })
        )
    };
    assert!(refused(&Matrix::zeros(n + 1, n + 1)));
    let mut asymmetric = density(n);
    asymmetric.set(0, 1, asymmetric.get(0, 1) + 1e-6);
    assert!(refused(&asymmetric));
    let mut nan = density(n);
    nan.set(2, 2, f64::NAN);
    assert!(refused(&nan));
    for (scope, word) in [
        (OutOfScope::PictureChange, "picture change"),
        (OutOfScope::TwoComponentScf, "two-component"),
        (OutOfScope::AtomicDensities, "atomic densities"),
    ] {
        let QError::Unsupported { what, hint } = scope.refusal() else {
            panic!("{scope:?} is not refused as unsupported");
        };
        assert!(what.contains(word), "{what}");
        assert!(hint.is_some());
    }
}
