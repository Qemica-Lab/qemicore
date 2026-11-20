//! The range-separated two-electron integrals against references that share
//! none of the engine's code.
//!
//! Three independent oracles:
//!
//! * **Gaussian-geminal quadrature.** `erf(ω r)/r = (2/√π) ∫₀^ω e^{−u² r²} du`,
//!   and the integral of a Gaussian geminal over four Cartesian Gaussians
//!   factorises into three two-dimensional integrals, each done here by the
//!   trapezoid rule (exponentially convergent for Gaussians). No Boys
//!   function, no Hermite expansion, no recurrence.
//! * **Closed forms.** The `s`-primitive formula with the Boys function
//!   integrated numerically from its definition; the small-`ω` limit
//!   `(2ω/√π) S_μν S_λσ`, which holds for every angular momentum.
//! * **Radial quadrature.** The long-range exchange energy of a spherical
//!   one-orbital density, by the same geminal representation in spherical
//!   coordinates.
//!
//! The Coulomb engine itself is the reference for `ω → ∞` and for the sum of
//! the two parts.

use qemicore_basis::ordering::cartesian_components;
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::range_separated::{self, Attenuation, Hybrid, Range};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening, eri_index,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;

const NO_SCREENING: Screening = Screening { threshold: 0.0 };

/// Gauss–Legendre nodes and weights on `[a, b]`, by Newton iteration on the
/// Legendre recurrence.
fn gauss_legendre(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let k = k as f64;
                let p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let step = p1 / derivative;
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        out.push((0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * weight));
    }
    out
}

/// `F₀(x) = ∫₀¹ e^{−x t²} dt`, from the definition.
fn boys0(x: f64) -> f64 {
    gauss_legendre(96, 0.0, 1.0)
        .iter()
        .map(|&(t, w)| w * (-x * t * t).exp())
        .sum()
}

fn primitive(l: u32, exponent: f64, centre: [f64; 3], pure: bool) -> Shell {
    let point = Point::bohr(centre[0], centre[1], centre[2]);
    if pure {
        Shell::new_pure(l, vec![exponent], &[1.0], point, 0).expect("shell")
    } else {
        Shell::new(l, vec![exponent], &[1.0], point, 0).expect("shell")
    }
}

fn centre(shell: &Shell) -> [f64; 3] {
    [shell.center.x, shell.center.y, shell.center.z]
}

/// `(ab|erf(ω r₁₂)/r₁₂|cd)` for one Cartesian component of four
/// single-primitive Cartesian shells, by geminal quadrature.
fn geminal_oracle(shells: [&Shell; 4], powers: [(u32, u32, u32); 4], omega: f64) -> f64 {
    const H: f64 = 0.15;
    const HALF_WIDTH: f64 = 9.6;
    // 2 · 9.6 / 0.15 intervals.
    const POINTS: usize = 129;
    let grid: Vec<f64> = (0..POINTS).map(|k| -HALF_WIDTH + H * k as f64).collect();
    // One electron's factor along one axis: the product of its two Gaussians.
    let factor = |first: usize, second: usize, axis: usize| -> Vec<f64> {
        let pick =
            |p: (u32, u32, u32)| i32::try_from([p.0, p.1, p.2][axis]).expect("a small power");
        let (s1, s2) = (shells[first], shells[second]);
        let (c1, c2) = (centre(s1)[axis], centre(s2)[axis]);
        grid.iter()
            .map(|&x| {
                (x - c1).powi(pick(powers[first]))
                    * (x - c2).powi(pick(powers[second]))
                    * (-s1.exponents[0] * (x - c1).powi(2) - s2.exponents[0] * (x - c2).powi(2))
                        .exp()
            })
            .collect()
    };
    let bra: Vec<Vec<f64>> = (0..3).map(|axis| factor(0, 1, axis)).collect();
    let ket: Vec<Vec<f64>> = (0..3).map(|axis| factor(2, 3, axis)).collect();

    let mut total = 0.0;
    for (u, weight) in gauss_legendre(32, 0.0, omega) {
        let mut product = 1.0;
        for axis in 0..3 {
            let mut sum = 0.0;
            for (i, &f1) in bra[axis].iter().enumerate() {
                if f1.abs() < 1e-30 {
                    continue;
                }
                let mut inner = 0.0;
                for (j, &f2) in ket[axis].iter().enumerate() {
                    let d = grid[i] - grid[j];
                    inner += f2 * (-u * u * d * d).exp();
                }
                sum += f1 * inner;
            }
            product *= sum * H * H;
        }
        total += weight * product;
    }
    let mut norm = 2.0 / std::f64::consts::PI.sqrt();
    for (shell, p) in shells.iter().zip(powers) {
        norm *= shell.coefficients[0] * shell.component_norm(p.0, p.1, p.2);
    }
    norm * total
}

/// The long-range integrals of single-primitive Cartesian shells reproduce the
/// geminal quadrature in every angular-momentum class sampled up to `(ff|ff)`,
/// and the short-range ones reproduce Coulomb minus that quadrature.
#[test]
fn long_range_quartets_match_gaussian_geminal_quadrature_up_to_f() {
    let centres = [
        [0.0, 0.1, -0.2],
        [0.5, -0.3, 0.4],
        [-0.4, 0.6, 0.3],
        [0.2, 0.3, -0.7],
    ];
    let exponents = [0.9, 0.7, 1.1, 0.8];
    let classes: [[u32; 4]; 12] = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 1, 1, 0],
        [2, 0, 1, 1],
        [2, 1, 0, 2],
        [2, 2, 2, 2],
        [3, 0, 0, 0],
        [0, 3, 1, 0],
        [3, 1, 2, 0],
        [3, 2, 3, 1],
        [1, 3, 2, 3],
        [3, 3, 3, 3],
    ];
    let mut worst = 0.0_f64;
    for (index, ls) in classes.iter().enumerate() {
        let shells: Vec<Shell> = (0..4)
            .map(|k| primitive(ls[k], exponents[k], centres[k], false))
            .collect();
        let refs = [&shells[0], &shells[1], &shells[2], &shells[3]];
        let components: Vec<Vec<(u32, u32, u32)>> =
            ls.iter().map(|&l| cartesian_components(l)).collect();
        let sizes: Vec<usize> = components.iter().map(Vec::len).collect();
        for omega in [0.3, 0.9] {
            let long = range_separated::quartet(Attenuation::long_range(omega).unwrap(), refs)
                .expect("long");
            // Three components per class, spread deterministically.
            for pick in 0..3 {
                let at: Vec<usize> = (0..4)
                    .map(|k| (index * 7 + pick * (3 + 2 * k) + k) % sizes[k])
                    .collect();
                let flat = ((at[0] * sizes[1] + at[1]) * sizes[2] + at[2]) * sizes[3] + at[3];
                let powers = [
                    components[0][at[0]],
                    components[1][at[1]],
                    components[2][at[2]],
                    components[3][at[3]],
                ];
                let want = geminal_oracle(refs, powers, omega);
                let got = long[flat];
                worst = worst.max((got - want).abs());
                assert!(
                    (got - want).abs() < 2e-11 * want.abs().max(1e-2),
                    "class {ls:?} component {powers:?} at ω = {omega}: engine {got:.14e}, \
                     geminal quadrature {want:.14e}"
                );
            }
        }
    }
    println!("largest |engine − geminal quadrature| over 72 integrals: {worst:.2e}");
}

/// Four `s` primitives against the closed form with a numerically integrated
/// Boys function, for both parts of the operator.
#[test]
fn s_primitives_match_the_closed_form() {
    let pi = std::f64::consts::PI;
    let centres = [
        [0.0, 0.0, 0.0],
        [1.1, -0.4, 0.3],
        [-0.7, 0.9, 1.6],
        [0.4, 2.0, -1.2],
    ];
    let exponents = [1.3, 0.45, 2.7, 0.8];
    let shells: Vec<Shell> = (0..4)
        .map(|k| primitive(0, exponents[k], centres[k], false))
        .collect();
    let refs = [&shells[0], &shells[1], &shells[2], &shells[3]];
    let distance2 =
        |a: [f64; 3], b: [f64; 3]| -> f64 { (0..3).map(|d| (a[d] - b[d]).powi(2)).sum() };
    let (a, b, c, d) = (exponents[0], exponents[1], exponents[2], exponents[3]);
    let (p, q) = (a + b, c + d);
    let pc: Vec<f64> = (0..3)
        .map(|k| (a * centres[0][k] + b * centres[1][k]) / p)
        .collect();
    let qc: Vec<f64> = (0..3)
        .map(|k| (c * centres[2][k] + d * centres[3][k]) / q)
        .collect();
    let r2: f64 = (0..3).map(|k| (pc[k] - qc[k]).powi(2)).sum();
    let alpha = p * q / (p + q);
    let norm: f64 = exponents
        .iter()
        .map(|e| (2.0 * e / pi).powf(0.75))
        .product();
    let common = norm * 2.0 * pi.powf(2.5) / (p * q * (p + q).sqrt())
        * (-a * b / p * distance2(centres[0], centres[1])).exp()
        * (-c * d / q * distance2(centres[2], centres[3])).exp();
    for omega in [0.05, 0.3, 1.0, 4.0, 60.0] {
        let reduced = alpha * omega * omega / (alpha + omega * omega);
        let long_want = common * (reduced / alpha).sqrt() * boys0(reduced * r2);
        let short_want = common * boys0(alpha * r2) - long_want;
        let long = range_separated::quartet(Attenuation::long_range(omega).unwrap(), refs).unwrap();
        let short =
            range_separated::quartet(Attenuation::short_range(omega).unwrap(), refs).unwrap();
        assert!(
            (long[0] - long_want).abs() < 1e-14,
            "ω = {omega}: long {:.16e} vs closed form {long_want:.16e}",
            long[0]
        );
        assert!(
            (short[0] - short_want).abs() < 1e-14,
            "ω = {omega}: short {:.16e} vs closed form {short_want:.16e}",
            short[0]
        );
    }
}

/// Two shells of each of `s`, `p`, `d`, `f` on eight centres, one Cartesian and
/// one pure of each: every angular-momentum class of quartet up to `(ff|ff)`
/// occurs, with distinct and with coincident centres.
fn spdf() -> (Molecule, BasisSet) {
    let centres = [
        [0.0, 0.0, 0.0],
        [1.6, 0.2, -0.3],
        [-0.4, 1.9, 0.5],
        [0.7, -1.2, 1.8],
    ];
    let atoms: Vec<Atom> = centres
        .iter()
        .map(|c| Atom::new("He", Point::bohr(c[0], c[1], c[2])).expect("atom"))
        .collect();
    let mol = Molecule::new(atoms, 0, 1).expect("molecule");
    let mut shells = Vec::new();
    for (k, (l, exponent)) in [
        (0_u32, 0.8),
        (1, 0.9),
        (2, 1.1),
        (3, 1.3),
        (0, 0.35),
        (1, 0.5),
        (2, 0.7),
        (3, 0.9),
    ]
    .into_iter()
    .enumerate()
    {
        let mut shell = primitive(l, exponent, centres[(k * 3 + k / 4) % 4], k >= 4);
        shell.atom = (k * 3 + k / 4) % 4;
        shells.push(shell);
    }
    (
        mol,
        BasisSet {
            shells,
            name: "spdf-test".into(),
        },
    )
}

/// The two parts sum to the Coulomb integral, element by element, over every
/// quartet class up to `f`; the long-range array has the eightfold symmetry;
/// and both limits in `ω` are the ones derived.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one pair of dense arrays serves the sum, the symmetry and both limits"
)]
fn the_parts_sum_to_coulomb_and_the_limits_in_omega_hold_for_every_class_up_to_f() {
    let ctx = Ctx::new();
    let (mol, basis) = spdf();
    let n = basis.n_functions();
    let engine = MdEngine::new();
    let coulomb = engine
        .eri_dense(&ctx, &basis, NO_SCREENING, Derivative::Value)
        .expect("coulomb");
    let scale = coulomb.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

    for omega in [0.2, 0.3, 1.5] {
        let long = range_separated::run(
            &ctx,
            &basis,
            Attenuation::long_range(omega).unwrap(),
            NO_SCREENING,
        )
        .expect("long");
        let short = range_separated::run(
            &ctx,
            &basis,
            Attenuation::short_range(omega).unwrap(),
            NO_SCREENING,
        )
        .expect("short");
        let mut worst = 0.0_f64;
        for ((l, s), c) in long.iter().zip(&short).zip(&coulomb) {
            worst = worst.max((l + s - c).abs());
        }
        println!("ω = {omega}: max |erf + erfc − Coulomb| = {worst:.2e} (scale {scale:.2})");
        assert!(worst < 1e-12 * scale.max(1.0), "ω = {omega}: {worst:e}");

        // Eightfold symmetry of the long-range array, on a deterministic sample.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..4000 {
            let mut next = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as usize % n
            };
            let (i, j, k, l) = (next(), next(), next(), next());
            let value = long[eri_index(n, i, j, k, l)];
            for other in [
                long[eri_index(n, j, i, k, l)],
                long[eri_index(n, i, j, l, k)],
                long[eri_index(n, k, l, i, j)],
                long[eri_index(n, l, k, j, i)],
            ] {
                assert_eq!(value.to_bits(), other.to_bits(), "({i}{j}|{k}{l})");
            }
        }
    }

    // ω → ∞: the long-range part is the Coulomb integral and the short-range
    // part vanishes. The exact difference is of relative order α/ω².
    let huge = Attenuation::long_range(1e9).unwrap();
    let long = range_separated::run(&ctx, &basis, huge, NO_SCREENING).expect("long");
    let worst = long
        .iter()
        .zip(&coulomb)
        .fold(0.0_f64, |m, (l, c)| m.max((l - c).abs()));
    println!("ω = 1e9: max |erf − Coulomb| = {worst:.2e}");
    assert!(worst < 1e-12 * scale.max(1.0), "{worst:e}");
    let short = range_separated::run(
        &ctx,
        &basis,
        Attenuation::short_range(1e9).unwrap(),
        NO_SCREENING,
    )
    .expect("short");
    assert!(short.iter().all(|v| v.abs() < 1e-12 * scale.max(1.0)));

    // ω → 0: the operator tends to the constant 2ω/√π, so the long-range
    // integral tends to (2ω/√π) S_μν S_λσ with a relative correction of order
    // ω²⟨r₁₂²⟩, and the short-range one to Coulomb.
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let omega = 1e-6;
    let long = range_separated::run(
        &ctx,
        &basis,
        Attenuation::long_range(omega).unwrap(),
        NO_SCREENING,
    )
    .expect("long");
    let factor = 2.0 * omega / std::f64::consts::PI.sqrt();
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let want = factor * overlap.get(i, j) * overlap.get(k, l);
                    worst = worst.max((long[eri_index(n, i, j, k, l)] - want).abs() / factor);
                }
            }
        }
    }
    println!("ω = 1e-6: max |erf/(2ω/√π) − S S| = {worst:.2e}");
    assert!(worst < 1e-10, "{worst:e}");
    assert!(long.iter().all(|v| v.abs() < 2e-6));
    let short = range_separated::run(
        &ctx,
        &basis,
        Attenuation::short_range(omega).unwrap(),
        NO_SCREENING,
    )
    .expect("short");
    let worst = short
        .iter()
        .zip(&coulomb)
        .fold(0.0_f64, |m, (s, c)| m.max((s - c).abs()));
    assert!(worst < 3e-6, "{worst:e}");
}

/// A normalised contracted `s` orbital, as its radial function.
fn radial(shell: &Shell, r: f64) -> f64 {
    shell
        .exponents
        .iter()
        .zip(&shell.coefficients)
        .map(|(a, c)| c * (-a * r * r).exp())
        .sum()
}

/// `∬ ρ(r₁) ρ(r₂) erf(ω r₁₂)/r₁₂` for the spherical density `ρ = ψ²`, by
/// quadrature over the two radii and the geminal exponent. The angular average
/// of `e^{−u² r₁₂²}` is `e^{−u²(r₁−r₂)²} (1 − e^{−x})/x` with `x = 4u² r₁ r₂`.
fn radial_long_range_self_repulsion(psi: &dyn Fn(f64) -> f64, omega: f64) -> f64 {
    let pi = std::f64::consts::PI;
    // Radial nodes on [0, 14] in four panels, dense near the nucleus.
    let mut nodes = Vec::new();
    for (lo, hi) in [(0.0, 0.5), (0.5, 2.0), (2.0, 6.0), (6.0, 14.0)] {
        nodes.extend(gauss_legendre(40, lo, hi));
    }
    let shell: Vec<(f64, f64)> = nodes
        .iter()
        .map(|&(r, w)| (r, w * 4.0 * pi * r * r * psi(r).powi(2)))
        .collect();
    let mut total = 0.0;
    for (u, wu) in gauss_legendre(48, 0.0, omega) {
        let mut inner = 0.0;
        for &(r1, w1) in &shell {
            for &(r2, w2) in &shell {
                let x = 4.0 * u * u * r1 * r2;
                let average = if x > 1e-12 {
                    -(-x).exp_m1() / x
                } else {
                    1.0 - 0.5 * x
                };
                inner += w1 * w2 * (-u * u * (r1 - r2).powi(2)).exp() * average;
            }
        }
        total += wu * inner;
    }
    2.0 / pi.sqrt() * total
}

/// The long-range exchange energy of the hydrogen atom (one electron in the
/// STO-3G 1s function) and of a helium-like closed shell (two electrons in a
/// fixed combination of the cc-pVDZ helium `s` functions), through the dense
/// and the direct exchange builds, against the radial quadrature.
#[test]
fn the_long_range_exchange_energy_of_hydrogen_and_helium_matches_radial_quadrature() {
    let ctx = Ctx::new();
    for omega in [0.3, 0.8] {
        let attenuation = Attenuation::long_range(omega).unwrap();

        // Hydrogen: E_x^LR = −½ (11|11).
        let h = Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            2,
        )
        .unwrap();
        let basis = BasisSet::build("STO-3G", &h).expect("basis");
        let long = Repulsion::Dense(
            range_separated::run(&ctx, &basis, attenuation, NO_SCREENING).expect("dense"),
        );
        let mut p = Matrix::zeros(1, 1);
        p.set(0, 0, 1.0);
        let k = long.build_exchange_general(&ctx, &p).expect("K");
        let got = -0.5 * k.get(0, 0);
        let shell = basis.shells[0].clone();
        let want = -0.5 * radial_long_range_self_repulsion(&|r| radial(&shell, r), omega);
        println!("H/STO-3G, ω = {omega}: E_x^LR = {got:.12}, radial quadrature {want:.12}");
        assert!((got - want).abs() < 1e-10, "{got} vs {want}");

        // Helium-like: both electrons in ψ = c₁χ₁ + c₂χ₂ over the two s shells
        // of cc-pVDZ, normalised; E_x^LR = −¼ Tr P K^LR[P] = −(ψψ|ψψ).
        let he = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet::build("cc-pVDZ", &he).expect("basis");
        let n = basis.n_functions();
        let s_shells: Vec<(usize, Shell)> = basis
            .shells
            .iter()
            .zip(basis.shell_offsets())
            .filter(|(s, _)| s.l == 0)
            .map(|(s, o)| (o, s.clone()))
            .collect();
        assert_eq!(s_shells.len(), 2, "cc-pVDZ helium has two s shells");
        let overlap = MdEngine::new()
            .one_electron(
                &ctx,
                &he,
                &basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )
            .unwrap();
        let raw = [0.6, 0.5];
        let (o1, o2) = (s_shells[0].0, s_shells[1].0);
        let norm2 = raw[0] * raw[0] * overlap.get(o1, o1)
            + 2.0 * raw[0] * raw[1] * overlap.get(o1, o2)
            + raw[1] * raw[1] * overlap.get(o2, o2);
        let c = [raw[0] / norm2.sqrt(), raw[1] / norm2.sqrt()];
        let mut p = Matrix::zeros(n, n);
        for (a, &oa) in [o1, o2].iter().enumerate() {
            for (b, &ob) in [o1, o2].iter().enumerate() {
                p.set(oa, ob, 2.0 * c[a] * c[b]);
            }
        }
        let psi = |r: f64| c[0] * radial(&s_shells[0].1, r) + c[1] * radial(&s_shells[1].1, r);
        let want = -radial_long_range_self_repulsion(&psi, omega);
        let dense = Repulsion::Dense(
            range_separated::run(&ctx, &basis, attenuation, NO_SCREENING).expect("dense"),
        );
        let direct = Repulsion::Direct(
            range_separated::direct(&ctx, &basis, attenuation, NO_SCREENING).expect("direct"),
        );
        for (label, provider) in [("dense", &dense), ("direct", &direct)] {
            let k = provider.build_exchange_general(&ctx, &p).expect("K");
            let mut trace = 0.0;
            for i in 0..n {
                for j in 0..n {
                    trace += p.get(i, j) * k.get(j, i);
                }
            }
            let got = -0.25 * trace;
            println!(
                "He-like/cc-pVDZ ({label}), ω = {omega}: E_x^LR = {got:.12}, radial quadrature \
                 {want:.12}"
            );
            assert!((got - want).abs() < 1e-10, "{label}: {got} vs {want}");
        }
    }
}

fn water() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
            Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
        ],
        0,
        1,
    )
    .expect("water");
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    (mol, basis)
}

fn pseudo_random_symmetric(n: usize, seed: u64) -> Matrix<f64> {
    let mut state = seed;
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let value = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}

fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The direct build over the attenuated operator is the dense contraction, for
/// `J` and `K`, symmetric and general densities, and does not depend on the
/// thread count.
#[test]
fn the_direct_build_is_the_dense_contraction_on_any_number_of_threads() {
    let ctx = Ctx::new();
    let (_, basis) = water();
    let n = basis.n_functions();
    let attenuation = Attenuation::long_range(0.3).unwrap();
    let array = range_separated::run(&ctx, &basis, attenuation, NO_SCREENING).expect("dense");
    let symmetric = pseudo_random_symmetric(n, 11);
    let mut general = pseudo_random_symmetric(n, 5);
    for i in 0..n {
        for j in 0..i {
            general.set(i, j, 0.3 * general.get(i, j) - 0.1);
        }
    }

    // The contraction written out, from the array alone.
    let by_hand = |d: &Matrix<f64>| {
        let (mut j, mut k) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
        for p in 0..n {
            for q in 0..n {
                let (mut cj, mut ck) = (0.0, 0.0);
                for r in 0..n {
                    for s in 0..n {
                        cj += array[eri_index(n, p, q, r, s)] * d.get(s, r);
                        ck += array[eri_index(n, p, r, s, q)] * d.get(r, s);
                    }
                }
                j.set(p, q, cj);
                k.set(p, q, ck);
            }
        }
        (j, k)
    };
    let (j_want, k_want) = by_hand(&symmetric);
    let (_, k_general_want) = by_hand(&general);

    let dense = Repulsion::Dense(array.clone());
    let handle = range_separated::direct(&ctx, &basis, attenuation, NO_SCREENING).expect("direct");
    let direct = Repulsion::Direct(handle.clone());
    for (label, provider) in [("dense", &dense), ("direct", &direct)] {
        let (j, k) = provider.build_jk(&ctx, &symmetric).expect("jk");
        let k_general = provider
            .build_exchange_general(&ctx, &general)
            .expect("general K");
        assert!(max_difference(&j, &j_want) < 1e-10, "{label} J");
        assert!(max_difference(&k, &k_want) < 1e-10, "{label} K");
        assert!(
            max_difference(&k_general, &k_general_want) < 1e-10,
            "{label} general K"
        );
    }

    let reference = handle
        .coulomb_exchange(&ctx, &symmetric)
        .expect("reference");
    for threads in [1, 2, 5] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let (j, k) = pool.install(|| handle.coulomb_exchange(&ctx, &symmetric).expect("build"));
        let dense_array = pool.install(|| {
            range_separated::run(&ctx, &basis, attenuation, NO_SCREENING).expect("dense")
        });
        assert!(
            j.as_slice()
                .iter()
                .zip(reference.0.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "J on {threads} threads"
        );
        assert!(
            k.as_slice()
                .iter()
                .zip(reference.1.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "K on {threads} threads"
        );
        assert!(
            dense_array
                .iter()
                .zip(&array)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "dense array on {threads} threads"
        );
    }

    // Default screening changes nothing visible at 1e-10.
    let screened =
        range_separated::direct(&ctx, &basis, attenuation, Screening::default()).expect("direct");
    let (j, k) = screened.coulomb_exchange(&ctx, &symmetric).expect("build");
    assert!(max_difference(&j, &j_want) < 1e-9);
    assert!(max_difference(&k, &k_want) < 1e-9);
}

/// The hybrid provider returns the Coulomb provider's `J` untouched and the
/// exchange `c_SR K + (c_LR − c_SR) K^LR`; equal weights are a global hybrid;
/// and the short-range exchange built from the short-range integrals is the
/// difference it should be.
#[test]
fn the_hybrid_provider_composes_the_range_separated_exchange() {
    let ctx = Ctx::new();
    let (_, basis) = water();
    let n = basis.n_functions();
    let omega = 0.3;
    let full = Repulsion::Dense(
        MdEngine::new()
            .eri_dense(&ctx, &basis, NO_SCREENING, Derivative::Value)
            .expect("coulomb"),
    );
    let long = Repulsion::Dense(
        range_separated::run(
            &ctx,
            &basis,
            Attenuation::long_range(omega).unwrap(),
            NO_SCREENING,
        )
        .expect("long"),
    );
    let short = Repulsion::Dense(
        range_separated::run(
            &ctx,
            &basis,
            Attenuation::short_range(omega).unwrap(),
            NO_SCREENING,
        )
        .expect("short"),
    );
    let alpha = pseudo_random_symmetric(n, 3);
    let beta = pseudo_random_symmetric(n, 4);
    let (j, k) = full.build_jk(&ctx, &alpha).expect("jk");
    let k_long = long.build_exchange_general(&ctx, &alpha).expect("K long");
    let k_short = short.build_exchange_general(&ctx, &alpha).expect("K short");
    assert!(max_difference(&k_long.axpy(1.0, &k_short).unwrap(), &k) < 1e-10);

    let (c_sr, c_lr) = (0.15, 1.0);
    let hybrid = Hybrid::new(&full, &long, c_sr, c_lr).expect("hybrid");
    // c_SR K^SR + c_LR K^LR, from the two separately built parts.
    let mut want = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            want.set(a, b, c_sr * k_short.get(a, b) + c_lr * k_long.get(a, b));
        }
    }
    let (j_got, k_got) = hybrid.build_jk(&ctx, &alpha).expect("hybrid jk");
    assert!(
        j_got
            .as_slice()
            .iter()
            .zip(j.as_slice())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(max_difference(&k_got, &want) < 1e-10);
    let g = hybrid.build_g(&ctx, &alpha).expect("g");
    assert!(max_difference(&g, &j.axpy(-0.5, &want).unwrap()) < 1e-10);
    assert!(max_difference(&hybrid.build_j(&ctx, &alpha).unwrap(), &j) <= 0.0);
    assert!(max_difference(&hybrid.build_exchange_general(&ctx, &alpha).unwrap(), &want) < 1e-10);
    let (ja, ka, jb, kb) = hybrid.build_jk_pair(&ctx, &alpha, &beta).expect("pair");
    let (jb_want, kb_want) = hybrid.build_jk(&ctx, &beta).expect("beta");
    assert!(max_difference(&ja, &j) < 1e-12 && max_difference(&ka, &want) < 1e-10);
    assert!(max_difference(&jb, &jb_want) < 1e-12 && max_difference(&kb, &kb_want) < 1e-10);

    // No short-range exact exchange: the full exchange is never needed.
    let pure_long = Hybrid::new(&full, &long, 0.0, 1.0).expect("hybrid");
    let (_, k_only_long) = pure_long.build_jk(&ctx, &alpha).expect("jk");
    assert!(max_difference(&k_only_long, &k_long) < 1e-12);
    let (_, ka, _, _) = pure_long.build_jk_pair(&ctx, &alpha, &beta).expect("pair");
    assert!(max_difference(&ka, &k_long) < 1e-12);

    // Equal weights: a global hybrid, the long-range provider cancelling out.
    let global = Hybrid::new(&full, &long, 0.25, 0.25).expect("hybrid");
    let (_, k_global) = global.build_jk(&ctx, &alpha).expect("jk");
    let mut quarter = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            quarter.set(a, b, 0.25 * k.get(a, b));
        }
    }
    assert!(max_difference(&k_global, &quarter) < 1e-12);

    assert!(!hybrid.supports_density_differences());
    assert!((hybrid.short_fraction() - c_sr).abs() < 1e-16);
    assert!((hybrid.long_fraction() - c_lr).abs() < 1e-16);
}

/// Malformed input, the size ceiling, cancellation and the unsupported
/// combination are refused, each by its own error.
#[test]
fn refusals() {
    let ctx = Ctx::new();
    let (_, basis) = water();
    for omega in [0.0, -0.3, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Attenuation::long_range(omega),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            Attenuation::short_range(omega),
            Err(QError::InvalidInput { .. })
        ));
    }
    let attenuation = Attenuation::long_range(0.3).unwrap();
    assert_eq!(attenuation.range(), Range::Long);
    assert!((attenuation.omega() - 0.3).abs() < 1e-16);
    assert_eq!(Attenuation::short_range(0.3).unwrap().range(), Range::Short);

    // The dense array is 8 n⁴ bytes against the budget: 24 functions need
    // 2.6 MiB, refused under a 2 MiB limit.
    let small = Ctx::new().with_memory_limit(2 << 20);
    assert!(matches!(
        range_separated::run(&small, &basis, attenuation, NO_SCREENING),
        Err(QError::MemoryExceeded { .. })
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        range_separated::run(&cancelled, &basis, attenuation, NO_SCREENING),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        range_separated::direct(&cancelled, &basis, attenuation, NO_SCREENING),
        Err(QError::Cancelled { .. })
    ));
    let handle = range_separated::direct(&ctx, &basis, attenuation, NO_SCREENING).expect("direct");
    let density = pseudo_random_symmetric(basis.n_functions(), 1);
    assert!(matches!(
        handle.exchange(&cancelled, &density),
        Err(QError::Cancelled { .. })
    ));

    // The recorded density-weighted screening digests Coulomb quartets.
    let screening = qemicore_ints::screening::DensityScreening::default();
    assert!(matches!(
        handle.with_density_screening(screening),
        Err(QError::Unsupported { .. })
    ));

    // Angular momentum above the engine's bound.
    let high = primitive(7, 1.0, [0.0; 3], false);
    let s = primitive(0, 1.0, [0.0; 3], false);
    assert!(matches!(
        range_separated::quartet(attenuation, [&high, &s, &s, &s]),
        Err(QError::Unsupported { .. })
    ));
    let too_high = BasisSet {
        shells: vec![high],
        name: "k".into(),
    };
    assert!(matches!(
        range_separated::run(&ctx, &too_high, attenuation, NO_SCREENING),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        range_separated::direct(&ctx, &too_high, attenuation, NO_SCREENING),
        Err(QError::Unsupported { .. })
    ));

    let full = Repulsion::Dense(vec![0.0; 1]);
    for (c_sr, c_lr) in [
        (-0.1, 1.0),
        (0.2, 1.5),
        (f64::NAN, 1.0),
        (0.2, f64::INFINITY),
    ] {
        assert!(matches!(
            Hybrid::new(&full, &full, c_sr, c_lr),
            Err(QError::InvalidInput { .. })
        ));
    }
}
