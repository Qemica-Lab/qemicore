//! The radial transforms and the Poisson solver against closed forms.
//!
//! A verified silicon document is edited in memory so that its radial arrays
//! are functions with known Fourier–Bessel transforms; the mesh, quadrature and
//! Bessel evaluation under test are the ones every real calculation uses.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use std::f64::consts::PI;

use qemicore_common::ctx::Ctx;
use qemicore_pbc::pseudo::library;
use qemicore_pw::{
    basis::{Cell, DenseGrid},
    scf,
    species::Species,
};
use qemicore_tensor::special::erfc;

const WAVEVECTORS: [f64; 6] = [0.0, 0.05, 0.4, 1.3, 3.7, 6.5];

/// `∫ r^{l+2} e^{−a r²} j_l(qr) dr = √π q^l e^{−q²/4a} / (2^{l+2} a^{l+3/2})`.
#[test]
fn gaussian_projectors_have_their_closed_form_bessel_transforms() {
    let ctx = Ctx::new();
    let loaded = library::load(&ctx, library::COLLECTION, "Si").unwrap();
    let mut document = loaded.document().clone();
    let r = document.payload.arrays["PP_R"].values.clone();
    let a = 1.3;
    // Channels 1, 3 and 5 of silicon are s, p and d.
    for (channel, l) in [(1, 0), (3, 1), (5, 2)] {
        let samples = &mut document
            .payload
            .arrays
            .get_mut(&format!("PP_BETA.{channel}"))
            .unwrap()
            .values;
        for (value, &x) in samples.iter_mut().zip(&r) {
            *value = x.powi(l + 1) * (-a * x * x).exp();
        }
    }
    let species = Species::from_document(&document).unwrap();
    for (index, l) in [(0_usize, 0_i32), (2, 1), (4, 2)] {
        assert_eq!(species.projectors()[index].l, l as usize);
        for q in WAVEVECTORS {
            let expected = PI.sqrt() * (-q * q / (4.0 * a)).exp()
                / (2.0_f64.powi(l + 2) * a.powf(f64::from(l) + 1.5));
            let got = species.projector_form(index, q);
            assert!(
                (got - expected).abs() < 1e-11 * expected.abs().max(1e-3),
                "l={l} q={q}: {got} vs {expected}"
            );
            let slope = species.projector_form_derivative(index, q);
            let expected_slope = -q / (2.0 * a) * expected;
            assert!(
                (slope - expected_slope).abs() < 1e-10,
                "l={l} q={q}: {slope} vs {expected_slope}"
            );
        }
    }
    // The real silicon projectors: Simpson with the closed Bessel forms against
    // a plain trapezoid sum with sin/cos written out, at wavevectors on both
    // sides of the series/closed-form switch.
    let silicon = Species::from_document(loaded.document()).unwrap();
    let (mesh, step) = (silicon.mesh(), silicon.mesh()[1] - silicon.mesh()[0]);
    for q in [0.7, 2.9, 5.1] {
        let s_wave: f64 = mesh
            .iter()
            .zip(silicon.projector_samples(0))
            .map(|(&x, &b)| {
                if x == 0.0 {
                    0.0
                } else {
                    step * x * b * (q * x).sin() / (q * x)
                }
            })
            .sum();
        assert!((silicon.projector_form(0, q) - s_wave).abs() < 1e-7, "{q}");
        let p_wave: f64 = mesh
            .iter()
            .zip(silicon.projector_samples(2))
            .map(|(&x, &b)| {
                let y = q * x;
                if x == 0.0 {
                    0.0
                } else {
                    step * x * b * (y.sin() / (y * y) - y.cos() / y) / q
                }
            })
            .sum();
        assert!((silicon.projector_form(2, q) - p_wave).abs() < 1e-7, "{q}");
    }
}

/// A local potential `−Z erf(√a r)/r` (a Gaussian-smeared point charge) has
/// `ṽ(G) = −4πZ e^{−G²/4a}/G²` and `α = πZ/a`; a Gaussian core density
/// `e^{−a r²}` has `ρ̃(G) = (π/a)^{3/2} e^{−G²/4a}`.
#[test]
fn local_core_and_atomic_form_factors_match_closed_forms() {
    let ctx = Ctx::new();
    let loaded = library::load(&ctx, library::COLLECTION, "Si").unwrap();
    let mut document = loaded.document().clone();
    let r = document.payload.arrays["PP_R"].values.clone();
    let (a, z) = (0.9_f64, 4.0);
    let fill =
        |document: &mut qemicore_pbc::pseudo::Document, key: &str, f: &dyn Fn(f64) -> f64| {
            let samples = &mut document.payload.arrays.get_mut(key).unwrap().values;
            for (value, &x) in samples.iter_mut().zip(&r) {
                *value = f(x);
            }
        };
    fill(&mut document, "PP_LOCAL", &|x| {
        if x == 0.0 {
            -2.0 * z * (a / PI).sqrt()
        } else {
            -z * (1.0 - erfc(a.sqrt() * x)) / x
        }
    });
    fill(&mut document, "PP_NLCC", &|x| (-a * x * x).exp());
    fill(&mut document, "PP_RHOATOM", &|x| {
        4.0 * PI * x * x * (-a * x * x).exp()
    });
    let species = Species::from_document(&document).unwrap();
    assert!((species.z_valence - z).abs() < 1e-15 && species.has_core());
    assert!(
        (species.alpha() - PI * z / a).abs() < 1e-9,
        "{}",
        species.alpha()
    );
    for g in &WAVEVECTORS[1..] {
        let gauss = (-g * g / (4.0 * a)).exp();
        let local = -4.0 * PI * z * gauss / (g * g);
        assert!(
            (species.local_form(*g) - local).abs() < 1e-8 * local.abs().max(1.0),
            "{g}"
        );
        let local_slope = 4.0 * PI * z * gauss * (2.0 / g.powi(3) + 0.5 / (a * g));
        assert!(
            (species.local_form_derivative(*g) - local_slope).abs()
                < 1e-7 * local_slope.abs().max(1.0),
            "{g}"
        );
        let core = (PI / a).powf(1.5) * gauss;
        assert!((species.core_form(*g) - core).abs() < 1e-10);
        assert!((species.atom_form(*g) - core).abs() < 1e-10);
        assert!((species.core_form_derivative(*g) + g / (2.0 * a) * core).abs() < 1e-10);
    }
    // Small G: the local form factor tends to −4πZ/G² + α.
    let small = 1e-3;
    assert!(
        (species.local_form(small) + 4.0 * PI * z / (small * small) - species.alpha()).abs() < 1e-4
    );
}

/// A lattice of Gaussian charges `q (a/π)^{3/2} e^{−a r²}` in a neutralising
/// background has `ρ(G) = (q/Ω) e^{−G²/4a}`, so `V_H(G) = 4π ρ(G)/G²`, and by
/// the Ewald identity (width `η = √(a/2)`) its Hartree energy in a cube of
/// side `L` is `q² [√(a/2π) − 2.837297479/(2L) + π/(aΩ)]` up to
/// `erfc(ηL)`-small image terms.
#[test]
fn the_poisson_solver_reproduces_a_gaussian_charge_lattice() {
    let ctx = Ctx::new();
    let (length, a, charge) = (8.0, 2.0_f64, 1.7);
    let cell = Cell::new(common::cubic(length));
    let grid = DenseGrid::new(&ctx, &cell, &cell, 20.0).unwrap();
    let dims = grid.dims();
    let norm = charge * (a / PI).powf(1.5);
    let mut density = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [i, j, k].map(|x| x as f64);
                let mut value = 0.0;
                for image in 0..27 {
                    let shift = [image / 9, image / 3 % 3, image % 3].map(|s| f64::from(s) - 1.0);
                    let r2: f64 = (0..3)
                        .map(|x| (length * (f[x] / dims[x] as f64 + shift[x])).powi(2))
                        .sum();
                    value += norm * (-a * r2).exp();
                }
                density.push(value);
            }
        }
    }
    let (potential, energy) = scf::hartree(&ctx, &cell, &grid, &density).unwrap();
    let volume = length.powi(3);
    let expected = charge
        * charge
        * ((a / (2.0 * PI)).sqrt() - 2.837_297_479 / (2.0 * length) + PI / (a * volume));
    assert!((energy - expected).abs() < 1e-8, "{energy} vs {expected}");
    let coefficients = grid.to_reciprocal(&ctx, &potential).unwrap();
    for n in [[1, 0, 0], [2, -1, 3], [0, 5, -5], [7, 7, 7]] {
        let g = cell.reciprocal(n.map(f64::from));
        let g2: f64 = g.iter().map(|x| x * x).sum();
        let expected = 4.0 * PI * charge / volume * (-g2 / (4.0 * a)).exp() / g2;
        let got = coefficients[grid.index_of(n)];
        assert!(
            (got[0] - expected).abs() < 1e-10 && got[1].abs() < 1e-10,
            "{n:?}: {got:?} vs {expected}"
        );
    }
    assert!(
        coefficients[0][0].abs() < 1e-14,
        "the G = 0 potential is zero"
    );
    assert!(scf::hartree(&ctx, &cell, &grid, &density[1..]).is_err());
}
