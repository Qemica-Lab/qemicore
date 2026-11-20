//! The Gaussian-geminal integrals of `qemicore_ints::f12` against references
//! that share none of the engine's code.
//!
//! * **Gauss–Hermite reference** (`fixtures/F12.md`), generated once: each
//!   Cartesian direction of a geminal integral is a two-dimensional integral
//!   of a polynomial times a Gaussian, done exactly by tensor-product
//!   Gauss–Hermite quadrature; `e^{−ωr²}/r` adds a Gauss–Legendre quadrature
//!   over `u` in `1/r = (2/√π)∫e^{−u²r²}du`. No Boys function, Hermite
//!   expansion or recurrence. The generator reproduces libcint's Coulomb
//!   integrals over the same shells to 1.1e-14.
//! * **Limits and identities** that hold for every angular momentum:
//!   `e^{−ωr²}/r → 1/r` as `ω → 0`, `r²e^{−λr²} = −∂_λ e^{−λr²}`, and the
//!   mixed-basis array against the Coulomb engine's dense array.

// Generated numbers (fixtures/F12.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/f12_geminal.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_ints::f12::{self, Geminal, Operator};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, eri_index};
use qemicore_mol::{Atom, Molecule, Point};

fn fixture_shells() -> Vec<Shell> {
    fixture::SHELLS
        .iter()
        .map(|&(l, exponents, coefficients, centre)| {
            let [x, y, z] = fixture::CENTRES[centre];
            Shell::new(
                l,
                exponents.to_vec(),
                coefficients,
                Point::bohr(x, y, z),
                centre,
            )
            .expect("shell")
        })
        .collect()
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, -0.143_225_816_552, 0.0)).expect("atom"),
            Atom::new("H", Point::bohr(1.638_036_840_407, 1.136_548_822_547, 0.0)).expect("atom"),
            Atom::new("H", Point::bohr(-1.638_036_840_407, 1.136_548_822_547, 0.0)).expect("atom"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

#[test]
fn every_operator_matches_the_gauss_hermite_reference_through_d() {
    let shells = fixture_shells();
    let geminal = Geminal::slater(fixture::GAMMA).expect("fit");
    let cases: [(&str, Operator<'_>, &[f64]); 4] = [
        ("g", Operator::Geminal(&geminal), &fixture::GEMINAL),
        (
            "g/r12",
            Operator::GeminalCoulomb(&geminal),
            &fixture::GEMINAL_COULOMB,
        ),
        (
            "g^2",
            Operator::GeminalSquared(&geminal),
            &fixture::GEMINAL_SQUARED,
        ),
        (
            "(grad g)^2",
            Operator::GeminalGradientSquared(&geminal),
            &fixture::GRADIENT_SQUARED,
        ),
    ];
    for (name, operator, reference) in cases {
        let mut offset = 0;
        let mut worst: f64 = 0.0;
        for q in fixture::QUARTETS {
            let block = f12::quartet(operator, q.map(|i| &shells[i])).expect("quartet");
            let expected = &reference[offset..offset + block.len()];
            for (got, want) in block.iter().zip(expected) {
                worst = worst.max((got - want).abs());
            }
            offset += block.len();
        }
        assert_eq!(offset, reference.len(), "{name}: fixture length");
        println!("{name}: largest deviation {worst:.2e}");
        assert!(worst < 1e-12, "{name}: {worst:e}");
    }
}

#[test]
fn the_geminal_coulomb_operator_becomes_coulomb_as_the_exponent_vanishes() {
    let shells = fixture_shells();
    let vanishing = Geminal::from_terms(&[(1.0, 1e-13)]).expect("geminal");
    for q in fixture::QUARTETS {
        let quartet = q.map(|i| &shells[i]);
        let coulomb = f12::quartet(Operator::Coulomb, quartet).expect("coulomb");
        let geminal = f12::quartet(Operator::GeminalCoulomb(&vanishing), quartet).expect("g/r");
        for (a, b) in coulomb.iter().zip(&geminal) {
            assert!((a - b).abs() < 1e-11, "{q:?}: {a} vs {b}");
        }
    }
}

#[test]
fn the_gradient_operator_is_the_exponent_derivative_of_the_geminal() {
    // (∇₁ e^{−ωr²})² = 4ω² r² e^{−2ωr²} = −4ω² ∂_λ e^{−λr²} at λ = 2ω, by a
    // central difference of the plain geminal, on pure shells up to d.
    let point = |x, y, z| Point::bohr(x, y, z);
    let shells = [
        Shell::new_pure(2, vec![0.8], &[1.0], point(0.0, 0.1, -0.2), 0).expect("d"),
        Shell::new_pure(1, vec![1.3, 0.35], &[0.5, 0.6], point(0.9, -0.4, 0.3), 1).expect("p"),
        Shell::new_pure(0, vec![2.1, 0.5], &[0.4, 0.7], point(-0.6, 0.7, 1.1), 2).expect("s"),
        Shell::new_pure(2, vec![0.6], &[1.0], point(0.2, -0.9, -0.5), 3).expect("d"),
    ];
    let omega = 0.7;
    let lambda = 2.0 * omega;
    let h = 1e-4;
    let gradient = Geminal::from_terms(&[(1.0, omega)]).expect("geminal");
    let up = Geminal::from_terms(&[(1.0, lambda + h)]).expect("geminal");
    let down = Geminal::from_terms(&[(1.0, lambda - h)]).expect("geminal");
    for q in [[0, 1, 2, 3], [3, 0, 0, 1], [2, 2, 3, 3], [1, 3, 0, 2]] {
        let quartet = q.map(|i| &shells[i]);
        let got = f12::quartet(Operator::GeminalGradientSquared(&gradient), quartet).expect("q");
        let plus = f12::quartet(Operator::Geminal(&up), quartet).expect("q");
        let minus = f12::quartet(Operator::Geminal(&down), quartet).expect("q");
        for ((g, p), m) in got.iter().zip(&plus).zip(&minus) {
            let expected = -4.0 * omega * omega * (p - m) / (2.0 * h);
            assert!((g - expected).abs() < 1e-8, "{q:?}: {g} vs {expected}");
        }
    }
}

#[test]
fn the_mixed_array_is_the_dense_coulomb_array_and_is_laid_out_by_quartet() {
    let ctx = Ctx::new();
    let mol = water();
    let obs = BasisSet::build("STO-3G", &mol).expect("basis");
    let ri = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("ri");
    let dense = MdEngine::new()
        .eri_dense(&ctx, &obs, Screening { threshold: 0.0 }, Derivative::Value)
        .expect("eri");
    let mixed = f12::run(&ctx, Operator::Coulomb, [&obs; 4]).expect("mixed");
    let n = obs.n_functions();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let a = mixed[((p * n + q) * n + r) * n + s];
                    let b = dense[eri_index(n, p, q, r, s)];
                    assert!((a - b).abs() < 1e-14, "({p}{q}|{r}{s})");
                }
            }
        }
    }

    // Two different bases on alternating indices, element by element against
    // the shell-quartet blocks, and bitwise across thread counts.
    let geminal = Geminal::slater(1.0).expect("fit");
    let bases = [&obs, &ri, &obs, &ri];
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| f12::run(&ctx, Operator::Geminal(&geminal), bases).expect("mixed"))
    };
    let one = run(1);
    let three = run(3);
    assert!(
        one.iter()
            .zip(&three)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let dims = bases.map(BasisSet::n_functions);
    let offsets = bases.map(BasisSet::shell_offsets);
    for (i, j, k, l) in [(0, 0, 0, 0), (2, 5, 1, 7), (4, 11, 3, 2)] {
        let block = f12::quartet(
            Operator::Geminal(&geminal),
            [&obs.shells[i], &ri.shells[j], &obs.shells[k], &ri.shells[l]],
        )
        .expect("block");
        let sizes = [
            obs.shells[i].size(),
            ri.shells[j].size(),
            obs.shells[k].size(),
            ri.shells[l].size(),
        ];
        for a in 0..sizes[0] {
            for b in 0..sizes[1] {
                for c in 0..sizes[2] {
                    for d in 0..sizes[3] {
                        let (p, q, r, s) = (
                            offsets[0][i] + a,
                            offsets[1][j] + b,
                            offsets[2][k] + c,
                            offsets[3][l] + d,
                        );
                        let got = one[((p * dims[1] + q) * dims[2] + r) * dims[3] + s];
                        let want = block[((a * sizes[1] + b) * sizes[2] + c) * sizes[3] + d];
                        assert_eq!(got.to_bits(), want.to_bits());
                    }
                }
            }
        }
    }
}
