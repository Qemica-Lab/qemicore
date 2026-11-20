//! The X2C picture change of the one-electron spin–orbit operator against
//! PySCF, and the mean field built on it.
//!
//! * **PySCF 2.13**, generated once (`fixtures/SOC_X2C.md`): for H₂O, HCl
//!   and HBr in STO-3G (rotated off every axis), the spin-free X2C-1e core
//!   Hamiltonian, the Breit–Pauli one-electron operator (`−int1e_pnucxp`),
//!   the same operator transformed with PySCF's own spin-free `X` and `R`
//!   in the decontracted basis (`(XRC)ᵀ (−int1e_pnucxp) (XRC)`), and the
//!   spin-dependent part of PySCF's full X2C-1e Hamiltonian
//!   (`SpinOrbitalX2CHelper`, spin–orbit inside the decoupling).
//! * **Direction**: the picture change shrinks the operator, more for the
//!   heavier atom (0.06 %, 0.5 %, 2.6 % of the largest element).
//! * **Full X2C-1e**: the spin-free-decoupling operator differs from the
//!   full one by well under half of its own picture change.
//! * **Mean field**: only the one-electron term changes.
//! * **Determinism** at one and three threads, bit for bit.

// Generated numbers, one matrix per line; formatting it would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/soc_x2c_pyscf.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_ints::relativistic::soc::mean_field::{self, Approximation};
use qemicore_ints::relativistic::soc::x2c::{self, OutOfScope};
use qemicore_ints::relativistic::x2c::{GaussianNuclei, gaussian_nuclear_hamiltonian};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

const SYSTEMS: [(&str, &fixture::System); 3] = [
    ("water", &fixture::WATER_STO3G),
    ("HCl", &fixture::HCL_STO3G),
    ("HBr", &fixture::HBR_STO3G),
];

fn system(spec: &fixture::System) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        spec.atoms
            .iter()
            .map(|(sym, p)| {
                // Bromine is outside the element table's symbols; its charge
                // is all this test needs.
                let z = match *sym {
                    "Br" => 35,
                    other => Atom::new(other, Point::bohr(0.0, 0.0, 0.0)).unwrap().z,
                };
                Atom {
                    z,
                    position: Point::bohr(p[0], p[1], p[2]),
                }
            })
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
            Shell::new(s.l, s.exponents.to_vec(), s.coefficients, centre, s.atom).unwrap()
        })
        .collect();
    (
        mol,
        BasisSet {
            shells,
            name: "x2c soc fixture".into(),
        },
    )
}

fn stored(spec: &fixture::System, name: &str) -> Matrix<f64> {
    let values = spec
        .matrices
        .iter()
        .find(|(label, _)| *label == name)
        .unwrap_or_else(|| panic!("{name} is not in the fixture"))
        .1;
    let n = values.len().isqrt();
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            m.set(i, j, values[i * n + j]);
        }
    }
    m
}

fn triple(spec: &fixture::System, name: &str) -> [Matrix<f64>; 3] {
    ["x", "y", "z"].map(|axis| stored(spec, &format!("{name}.{axis}")))
}

fn max_diff(a: &[Matrix<f64>; 3], b: &[Matrix<f64>; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.axpy(-1.0, y).unwrap().max_abs())
        .fold(0.0, f64::max)
}

fn max_abs(a: &[Matrix<f64>; 3]) -> f64 {
    a.iter().map(Matrix::max_abs).fold(0.0, f64::max)
}

#[test]
fn agrees_with_pyscf() {
    let ctx = Ctx::new();
    for (name, spec) in SYSTEMS {
        let (mol, basis) = system(spec);
        let h = qemicore_ints::relativistic::x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis)
            .unwrap();
        assert_eq!(h.expansion.basis().n_functions(), spec.primitive_functions);
        let hcore = stored(spec, "hcore_sf_x2c");
        let error = h.hcore.axpy(-1.0, &hcore).unwrap().max_abs() / hcore.max_abs();
        assert!(error < 1e-11, "{name}: sf-X2C core {error:e}");
        drop(h);

        let one = x2c::one_electron(&ctx, &mol, &basis).unwrap();
        let bp = triple(spec, "z_breit_pauli");
        let error = max_diff(&one.breit_pauli, &bp) / max_abs(&bp);
        assert!(error < 1e-10, "{name}: Breit-Pauli {error:e}");
        let theirs = triple(spec, "z_x2c");
        let error = max_diff(&one.matrices, &theirs) / max_abs(&theirs);
        assert!(error < 1e-11, "{name}: picture-changed {error:e}");
        let change = max_diff(&theirs, &bp) / max_abs(&bp);
        assert!(
            (one.relative_change / change - 1.0).abs() < 1e-5,
            "{name}: relative change {} vs {change}",
            one.relative_change
        );
    }
}

#[test]
fn the_picture_change_shrinks_the_operator_more_for_heavier_atoms() {
    let mut previous = 0.0;
    for (name, spec) in SYSTEMS {
        let bp = triple(spec, "z_breit_pauli");
        let x2c = triple(spec, "z_x2c");
        let norm = |m: &[Matrix<f64>; 3]| m.iter().map(Matrix::norm_squared).sum::<f64>().sqrt();
        let shrink = 1.0 - norm(&x2c) / norm(&bp);
        assert!(shrink > previous, "{name}: {shrink:e} after {previous:e}");
        previous = shrink;
    }
    // HBr: a 2.6 % change of the largest element, and the norm 2.6 % smaller.
    assert!(previous > 0.02 && previous < 0.03, "{previous}");
}

/// Spin–orbit coupling inside the decoupling (PySCF's full X2C-1e) moves
/// the operator by a fraction of the picture change: 31 %, 23 % and 20 %
/// for water, HCl and HBr on the generation date.
#[test]
fn the_spin_free_decoupling_is_close_to_full_x2c() {
    for (name, spec) in SYSTEMS {
        let bp = triple(spec, "z_breit_pauli");
        let x2c = triple(spec, "z_x2c");
        let full = triple(spec, "z_x2c_full");
        let picture_change = max_diff(&x2c, &bp);
        let remainder = max_diff(&x2c, &full);
        assert!(
            remainder < 0.35 * picture_change,
            "{name}: full-X2C remainder {remainder:e}, picture change {picture_change:e}"
        );
        // Full X2C-1e shrinks the operator further, in the same direction.
        assert!(max_diff(&full, &bp) > picture_change, "{name}");
    }
}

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

#[test]
#[allow(clippy::float_cmp, reason = "the unchanged parts are the same bits")]
fn the_mean_field_changes_only_its_one_electron_term() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::HCL_STO3G);
    let d = density(basis.n_functions());
    for approximation in [Approximation::Full, Approximation::OneCentre] {
        let bp = mean_field::run(&ctx, &mol, &basis, &d, approximation).unwrap();
        let field = x2c::run(&ctx, &mol, &basis, &d, approximation).unwrap();
        let x = &field.mean_field;
        assert_eq!(x.approximation, approximation);
        assert_eq!(x.quartets, bp.quartets);
        assert_eq!(max_diff(&x.coulomb, &bp.coulomb), 0.0);
        assert_eq!(max_diff(&x.exchange, &bp.exchange), 0.0);
        assert_eq!(
            max_diff(&field.breit_pauli_one_electron, &bp.one_electron),
            0.0
        );
        let one = x2c::one_electron(&ctx, &mol, &basis).unwrap();
        assert_eq!(max_diff(&x.one_electron, &one.matrices), 0.0);
        // total − one-electron is the same two-electron mean field.
        for k in 0..3 {
            let two_x = x.total[k].axpy(-1.0, &x.one_electron[k]).unwrap();
            let two_bp = bp.total[k].axpy(-1.0, &bp.one_electron[k]).unwrap();
            let gap = two_x.axpy(-1.0, &two_bp).unwrap().max_abs();
            assert!(gap < 1e-12 * two_bp.max_abs().max(1.0), "{gap:e}");
        }
    }
}

#[test]
fn a_finite_nucleus_is_refused_by_name() {
    let ctx = Ctx::new();
    let (mol, basis) = system(&fixture::WATER_STO3G);
    let nuclei =
        GaussianNuclei::from_rms_radii(&[5.2e-5, 1.6e-5, 1.6e-5].map(Length::bohr)).unwrap();
    let h = gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap();
    let err = x2c::one_electron_from(&ctx, &mol, &h).unwrap_err();
    assert_eq!(err, OutOfScope::FiniteNucleus.refusal());
    assert!(matches!(err, QError::Unsupported { .. }));
}

#[test]
fn deterministic_across_thread_counts() {
    let (mol, basis) = system(&fixture::HCL_STO3G);
    let d = density(basis.n_functions());
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let ctx = Ctx::new();
            x2c::run(&ctx, &mol, &basis, &d, Approximation::Full)
                .unwrap()
                .mean_field
                .total
        })
    };
    let (a, b) = (run(1), run(3));
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.as_slice(), y.as_slice());
    }
}
