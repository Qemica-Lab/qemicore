//! VV10 nonlocal correlation against closed forms, independent quadrature and
//! the published tables.
//!
//! * The uniform-gas limit by a radial quadrature of the kernel written here.
//! * Energy–potential consistency by finite differences of the energy, at the
//!   level of the sampled density and at the level of the density matrix.
//! * The asymptotic `C₆` coefficient of the exact hydrogen density by a
//!   double radial quadrature written here, and the interaction of two
//!   distant atoms against `−C₆/R⁶`.
//! * Published numbers: `β` for `b = 5.9`; the VV10 energies of H, He, Ne and
//!   Ar implied by Table III of the VV10 paper; the rare-gas `C₆`
//!   coefficients of Table II of the local-polarizability paper.
//!
//! Sources, both read on 2026-10-14: O. A. Vydrov and T. Van Voorhis,
//! J. Chem. Phys. 133, 244103 (2010), as arXiv:1009.1421v2 ("the VV10
//! paper"); and Phys. Rev. A 81, 062708 (2010), as arXiv:1004.4850v2 ("the
//! local-polarizability paper").

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::nonlocal::{self, Local, MAX_POINTS, Parameters, Samples, Vv10, pair_kernel};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_tensor::dense::Matrix;

const PI: f64 = std::f64::consts::PI;

/// Gauss–Legendre nodes and weights on `[a, b]`.
fn gauss_legendre(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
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

fn grid(radial: usize, angular_degree: u32) -> GridSettings {
    GridSettings {
        radial,
        angular_degree,
        prune: false,
    }
}

fn atom(symbol: &str, multiplicity: u32) -> Molecule {
    Molecule::new(
        vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
        0,
        multiplicity,
    )
    .expect("molecule")
}

/// `β` for the paper's own `b`: Section IV prints
/// `β = (1/32)(3/5.9²)^{3/4} = 0.00497`.
#[test]
fn beta_is_the_published_constant() {
    let beta = Parameters::new(5.9, 0.0093).unwrap().beta();
    println!("β(b = 5.9) = {beta:.6} (published 0.00497)");
    assert!((beta - 0.00497).abs() < 5e-6, "{beta}");
}

/// The uniform-gas limit, Eq. (11): for a uniform density the nonlocal energy
/// per electron, `2π n ∫₀^∞ R² Φ dR`, is `−β` whatever the density, so the
/// functional vanishes. The radial integral is done here, over the public
/// kernel, by Gauss–Legendre on `R = x/(1 − x)`.
#[test]
fn the_functional_vanishes_for_a_uniform_density() {
    let nodes = gauss_legendre(400, 0.0, 1.0);
    for b in [4.0, 5.9, 6.0, 6.3] {
        for c in [0.0089, 0.01] {
            let parameters = Parameters::new(b, c).unwrap();
            for density in [1e-4, 3e-3, 0.05, 1.0, 40.0] {
                let local = Local::at(parameters, density, 0.0);
                let mut integral = 0.0;
                for &(x, w) in &nodes {
                    let r = x / (1.0 - x);
                    let jacobian = 1.0 / ((1.0 - x) * (1.0 - x));
                    integral += w * jacobian * r * r * pair_kernel(local, local, r * r);
                }
                let per_electron = 2.0 * PI * density * integral;
                assert!(
                    (per_electron + parameters.beta()).abs() < 1e-9 * parameters.beta(),
                    "b = {b}, n = {density}: ε = {per_electron:e}, −β = {:e}",
                    -parameters.beta()
                );
            }
        }
    }
}

/// A deterministic scatter of points with densities over four decades.
fn scatter(count: usize, seed: u64) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut points, mut weights, mut density, mut gamma) = (vec![], vec![], vec![], vec![]);
    for _ in 0..count {
        points.push([4.0 * next() - 2.0, 4.0 * next() - 2.0, 4.0 * next() - 2.0]);
        weights.push(0.05 + 0.4 * next());
        let n = 10f64.powf(-4.0 * next());
        density.push(n);
        // |∇n|/n between 0 and 4, including exact zeros.
        let ratio = if next() < 0.15 { 0.0 } else { 4.0 * next() };
        gamma.push((ratio * n).powi(2));
    }
    (points, weights, density, gamma)
}

/// `w_i F_n(r_i)` and `w_i F_γ(r_i)` are the partial derivatives of the summed
/// energy with respect to the density and the squared gradient at point `i`:
/// Eqs. (18)–(21) against central differences of Eq. (13).
#[test]
fn the_sampled_potential_is_the_derivative_of_the_sampled_energy() {
    let ctx = Ctx::new();
    let parameters = Parameters::new(6.0, 0.01).unwrap();
    let (points, weights, density, gamma) = scatter(48, 7);
    let energy = |density: &[f64], gamma: &[f64]| {
        nonlocal::run(
            &ctx,
            parameters,
            &Samples {
                points: &points,
                weights: &weights,
                density,
                gradient_squared: gamma,
            },
        )
        .expect("run")
        .energy
    };
    let reference = nonlocal::run(
        &ctx,
        parameters,
        &Samples {
            points: &points,
            weights: &weights,
            density: &density,
            gradient_squared: &gamma,
        },
    )
    .expect("run");
    assert_eq!(reference.active, 48);
    let (mut worst_n, mut worst_g) = (0.0_f64, 0.0_f64);
    for i in 0..points.len() {
        let h = 1e-5 * density[i];
        let (mut up, mut down) = (density.clone(), density.clone());
        up[i] += h;
        down[i] -= h;
        let numeric = (energy(&up, &gamma) - energy(&down, &gamma)) / (2.0 * h);
        let analytic = weights[i] * reference.v_density[i];
        worst_n = worst_n.max((numeric - analytic).abs() / analytic.abs().max(1e-6));
        assert!(
            (numeric - analytic).abs() < 2e-7 * analytic.abs().max(1e-6),
            "point {i}: ∂E/∂n = {analytic:e}, finite difference {numeric:e}"
        );
        // γ. Where it is exactly zero the energy is even in |∇n|, the
        // derivative vanishes identically, and there is nothing to difference.
        let analytic = weights[i] * reference.v_gradient[i];
        if gamma[i] == 0.0 {
            assert!(analytic == 0.0, "point {i}: ∂E/∂γ at γ = 0 is {analytic:e}");
            continue;
        }
        // Compared as energy differences, with a floor at the rounding of
        // the summed energy: where the derivative is tiny the difference is
        // a few units in the last place of the energy and no more.
        let h = 1e-3 * gamma[i];
        let (mut up, mut down) = (gamma.clone(), gamma.clone());
        up[i] += h;
        down[i] -= h;
        let difference = energy(&density, &up) - energy(&density, &down);
        let predicted = 2.0 * h * analytic;
        worst_g = worst_g.max((difference - predicted).abs() / predicted.abs().max(1e-12));
        assert!(
            (difference - predicted).abs() < 5e-6 * predicted.abs() + 2e-16,
            "point {i}: predicted ΔE = {predicted:e}, found {difference:e}"
        );
    }
    println!(
        "worst relative ∂E/∂n defect {worst_n:.1e}; worst relative ∂E/∂γ defect {worst_g:.1e}"
    );
    // A point below the density cutoff takes no part.
    let mut thin = density.clone();
    thin[3] = 1e-13;
    let out = nonlocal::run(
        &ctx,
        parameters,
        &Samples {
            points: &points,
            weights: &weights,
            density: &thin,
            gradient_squared: &gamma,
        },
    )
    .expect("run");
    assert_eq!(out.active, 47);
    assert!(out.v_density[3] == 0.0 && out.v_gradient[3] == 0.0);
}

fn helium_hydride() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0.1, -0.2, 0.0)).expect("He"),
            Atom::new("H", Point::bohr(0.9, 0.6, 1.3)).expect("H"),
            Atom::new("H", Point::bohr(-1.4, 1.1, -0.5)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    (mol, basis)
}

fn scf_density(mol: &Molecule, basis: &BasisSet) -> Matrix<f64> {
    rhf::run(
        &Ctx::new(),
        mol,
        basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf")
    .density
}

/// The Kohn–Sham matrix of Eq. (17) is the derivative of the energy with
/// respect to the density matrix: `Σ V_μν Δ_μν` against a central difference
/// of the energy along symmetric directions `Δ`, with `p` and `d` functions.
#[test]
fn the_fock_matrix_is_the_derivative_of_the_energy() {
    let ctx = Ctx::new();
    let (mol, basis) = helium_hydride();
    let n = basis.n_functions();
    let density = scf_density(&mol, &basis);
    let vv = Vv10::new(
        &ctx,
        &mol,
        &basis,
        Parameters::new(6.0, 0.01).unwrap(),
        grid(24, 9),
    )
    .expect("vv10");
    let value = vv.evaluate(&ctx, &density).expect("evaluate");
    assert!(value.potential.is_symmetric(1e-13));
    let mut state = 99_u64;
    for trial in 0..3 {
        let mut direction = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                direction.set(i, j, v);
                direction.set(j, i, v);
            }
        }
        let mut analytic = 0.0;
        for i in 0..n {
            for j in 0..n {
                analytic += value.potential.get(i, j) * direction.get(i, j);
            }
        }
        let h = 1e-5;
        let up = vv
            .evaluate(&ctx, &density.axpy(h, &direction).unwrap())
            .expect("up")
            .energy;
        let down = vv
            .evaluate(&ctx, &density.axpy(-h, &direction).unwrap())
            .expect("down")
            .energy;
        let numeric = (up - down) / (2.0 * h);
        println!("direction {trial}: Tr VΔ = {analytic:.10e}, finite difference {numeric:.10e}");
        assert!(
            (analytic - numeric).abs() < 2e-8 * analytic.abs().max(1e-3),
            "{analytic} vs {numeric}"
        );
    }
}

/// The exact hydrogen density on a one-atom grid.
fn exact_hydrogen(
    settings: GridSettings,
    centre: [f64; 3],
) -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mol = Molecule::new(
        vec![Atom::new("H", Point::bohr(centre[0], centre[1], centre[2])).unwrap()],
        0,
        2,
    )
    .unwrap();
    let grid = MolecularGrid::build(&Ctx::new(), &mol, settings).expect("grid");
    let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
    let density: Vec<f64> = points
        .iter()
        .map(|p| {
            let r = (0..3)
                .map(|k| (p[k] - centre[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            (-2.0 * r).exp() / PI
        })
        .collect();
    // n = e^{−2r}/π has |∇n| = 2n.
    let gamma: Vec<f64> = density.iter().map(|n| 4.0 * n * n).collect();
    (points, grid.weights.clone(), density, gamma)
}

/// `C₆` of the exact hydrogen density from Eq. (14) of the
/// local-polarizability paper, by a double radial quadrature: with
/// `n = e^{−2r}/π`, `ω₀² = 16 C + (4/3) e^{−2r}`.
fn hydrogen_c6_by_radial_quadrature(c: f64) -> f64 {
    let mut nodes = Vec::new();
    for (lo, hi) in [
        (0.0, 1.0),
        (1.0, 3.0),
        (3.0, 6.0),
        (6.0, 10.0),
        (10.0, 16.0),
        (16.0, 26.0),
        (26.0, 45.0),
    ] {
        nodes.extend(gauss_legendre(60, lo, hi));
    }
    let shell: Vec<(f64, f64)> = nodes
        .iter()
        .map(|&(r, w)| {
            let n = (-2.0 * r).exp() / PI;
            (
                w * 4.0 * PI * r * r * n,
                (16.0 * c + 4.0 * PI * n / 3.0).sqrt(),
            )
        })
        .collect();
    let mut total = 0.0;
    for &(m1, w1) in &shell {
        for &(m2, w2) in &shell {
            total += m1 * m2 / (w1 * w2 * (w1 + w2));
        }
    }
    1.5 * total
}

/// The asymptotic coefficient of the exact hydrogen density: the grid sum
/// against the radial quadrature, and both beside the published value.
///
/// Table III of the local-polarizability paper prints 6.75 for hydrogen
/// (`C = 0.0089`), computed from a Hartree–Fock density in aug-cc-pVQZ. The
/// exact density gives 6.218 by two independent routes here. The difference
/// is the basis: where the most diffuse Gaussian carries the density,
/// `|∇n/n| = 4αr` is below the exact `2` out to `r = 1/(2α)`, the local gap
/// is too small there and the polarizability too large. aug-cc-pVQZ is not
/// vendored, so the published number is printed, not asserted; the static
/// polarizability from the same model, 4.2375, is the value the paper's
/// Fig. 1 plots at zero frequency.
#[test]
fn the_asymptotic_coefficient_of_the_exact_hydrogen_density_matches_radial_quadrature() {
    let ctx = Ctx::new();
    for c in [0.0089, 0.0093, 0.01] {
        let want = hydrogen_c6_by_radial_quadrature(c);
        let (points, weights, density, gamma) = exact_hydrogen(grid(60, 9), [0.0; 3]);
        let samples = Samples {
            points: &points,
            weights: &weights,
            density: &density,
            gradient_squared: &gamma,
        };
        let got = nonlocal::c6(&ctx, c, &samples, &samples).expect("c6");
        println!(
            "H (exact density), C = {c}: C6 = {got:.5} on the grid, {want:.5} by radial quadrature"
        );
        assert!((got - want).abs() < 2e-5 * want, "{got} vs {want}");
    }
    let c6 = hydrogen_c6_by_radial_quadrature(0.0089);
    println!(
        "H, C = 0.0089: exact density {c6:.3}; published (HF/aug-cc-pVQZ density, Table III, read) \
         6.75; accurate (same table, read) 6.50"
    );
    assert!((c6 - 6.2178).abs() < 1e-3);
}

/// Two exact hydrogen densities far apart: the cross term of the double sum
/// tends to `−C₆/R⁶` (Eq. 7), with the correction falling as `1/R²`.
#[test]
fn the_interaction_of_distant_atoms_tends_to_c6_over_r6() {
    let ctx = Ctx::new();
    let parameters = Parameters::new(6.0, 0.01).unwrap();
    let (pa, wa, na, ga) = exact_hydrogen(grid(40, 9), [0.0; 3]);
    let a = Samples {
        points: &pa,
        weights: &wa,
        density: &na,
        gradient_squared: &ga,
    };
    let c6 = nonlocal::c6(&ctx, parameters.c(), &a, &a).expect("c6");
    let mut previous = f64::INFINITY;
    for separation in [20.0_f64, 40.0, 80.0] {
        let (pb, wb, nb, gb) = exact_hydrogen(
            grid(40, 9),
            [0.3 * separation, 0.0, 0.91_f64.sqrt() * separation],
        );
        let b = Samples {
            points: &pb,
            weights: &wb,
            density: &nb,
            gradient_squared: &gb,
        };
        let energy = nonlocal::interaction(&ctx, parameters, &a, &b).expect("interaction");
        let ratio = -energy * separation.powi(6) / c6;
        println!("R = {separation}: −E R⁶/C6 = {ratio:.6}");
        let defect = (ratio - 1.0).abs();
        assert!(defect < previous, "the ratio must approach one");
        previous = defect;
    }
    assert!(previous < 2e-3, "at R = 80 the defect is {previous:e}");
}

/// The VV10 energies of atoms implied by Table III of the VV10 paper.
///
/// The table lists total energies with rPW86-PBE and with VV10 (rPW86-PBE
/// plus `E_c^VV10`, `b = 5.9`, `C = 0.0093`), self-consistently in aug-pc-4.
/// Their difference is `E_c^VV10` to first order in the density change:
/// H 0.004, He 0.010, Ne 0.045, Ar 0.079 Hartree, each a difference of two
/// numbers printed to three decimals. Here the functional is evaluated on
/// the exact hydrogen density and on Hartree–Fock/cc-pVDZ densities (cc-pVTZ
/// moves them by 1e-5 or less); the bracket is the rounding of the table
/// (±0.001) and nothing else.
#[test]
fn the_atomic_energies_reproduce_table_iii_of_the_vv10_paper() {
    let ctx = Ctx::new();
    let parameters = Parameters::new(5.9, 0.0093).unwrap();

    let (points, weights, density, gamma) = exact_hydrogen(grid(40, 9), [0.0; 3]);
    let hydrogen = nonlocal::run(
        &ctx,
        parameters,
        &Samples {
            points: &points,
            weights: &weights,
            density: &density,
            gradient_squared: &gamma,
        },
    )
    .expect("run");
    let published = -0.505 - (-0.509);
    println!(
        "H (exact density): E_c^VV10 = {:.5}; Table III difference (read) {published:.3}",
        hydrogen.energy
    );
    assert!((hydrogen.energy - published).abs() < 1.0e-3);
    assert!((hydrogen.electrons - 1.0).abs() < 1e-6);

    for (symbol, vv10, parent) in [
        ("He", -2.916, -2.926),
        ("Ne", -129.114, -129.159),
        ("Ar", -527.876, -527.955),
    ] {
        let mol = atom(symbol, 1);
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let density = scf_density(&mol, &basis);
        let value = Vv10::new(&ctx, &mol, &basis, parameters, grid(50, 11))
            .expect("vv10")
            .evaluate(&ctx, &density)
            .expect("evaluate");
        let published: f64 = vv10 - parent;
        println!(
            "{symbol} (HF/cc-pVDZ density): E_c^VV10 = {:.5}; Table III difference (read) \
             {published:.3}",
            value.energy
        );
        assert!(
            (value.energy - published).abs() < 1.0e-3,
            "{symbol}: {} vs {published}",
            value.energy
        );
        // The paper found the functional positive for every system it tried.
        assert!(value.energy > 0.0);
    }
}

/// The rare-gas `C₆` coefficients beside Table II of the local-polarizability
/// paper (`C = 0.0089`): He 1.45, Ne 8.44, Ar 70.08, computed there from
/// LC-ωPBE08 densities in aug-cc-pVQZ; accurate values 1.46, 6.35, 64.42.
///
/// Here the densities are Hartree–Fock in aug-cc-pVDZ, the largest augmented
/// basis vendored. The coefficient is sensitive to the density tail through
/// `|∇n/n|⁴`: between cc-pVQZ and aug-cc-pVDZ it moves by 5 % (He), 7 % (Ne)
/// and 2 % (Ar), and the published densities differ in both basis and
/// method. The assertion is therefore a bracket of 12 %, and the comparison
/// is printed; it is not a reproduction under identical conditions.
#[test]
fn the_rare_gas_asymptotic_coefficients_are_near_the_published_table() {
    let ctx = Ctx::new();
    println!(
        "C6 (a.u.), C = 0.0089: here (HF/aug-cc-pVDZ) | published model (read) | accurate (read)"
    );
    for (symbol, published, accurate) in
        [("He", 1.45, 1.46), ("Ne", 8.44, 6.35), ("Ar", 70.08, 64.42)]
    {
        let mol = atom(symbol, 1);
        let basis = BasisSet::build("aug-cc-pVDZ", &mol).expect("basis");
        let density = scf_density(&mol, &basis);
        let vv = Vv10::new(
            &ctx,
            &mol,
            &basis,
            Parameters::new(6.0, 0.0089).unwrap(),
            grid(40, 11),
        )
        .expect("vv10");
        let sampled = vv.sample(&ctx, &density).expect("sample");
        let samples = Samples {
            points: vv.positions(),
            weights: &vv.grid().weights,
            density: &sampled.density,
            gradient_squared: &sampled.gradient_squared,
        };
        let c6 = nonlocal::c6(&ctx, 0.0089, &samples, &samples).expect("c6");
        println!(
            "{symbol}: {c6:8.3} | {published:8.2} | {accurate:8.2}   ({:+.1} % from the published model)",
            100.0 * (c6 / published - 1.0)
        );
        assert!(
            (c6 / published - 1.0).abs() < 0.12,
            "{symbol}: {c6} vs {published}"
        );
    }
}

/// Four hydrogens off every symmetry element, in a basis of `s` functions
/// only, so that one density matrix describes the molecule in any orientation.
fn hydrogen_cluster(transform: &dyn Fn([f64; 3]) -> [f64; 3]) -> Molecule {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.5, 0.2, -0.1],
        [0.4, 1.7, 0.3],
        [-0.3, 0.5, 1.9],
    ];
    Molecule::new(
        positions
            .iter()
            .map(|&r| {
                let [x, y, z] = transform(r);
                Atom::new("H", Point::bohr(x, y, z)).expect("H")
            })
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// The energy does not depend on where the molecule is or how it is turned,
/// to the accuracy of the quadrature, and converges with the grid.
#[test]
fn the_energy_is_invariant_to_rigid_motion_and_converges_with_the_grid() {
    let ctx = Ctx::new();
    let parameters = Parameters::new(6.0, 0.01).unwrap();
    let identity = |r: [f64; 3]| r;
    let reference = hydrogen_cluster(&identity);
    let basis = BasisSet::build("STO-3G", &reference).expect("basis");
    let density = scf_density(&reference, &basis);
    let energy_of = |mol: &Molecule, settings: GridSettings| {
        let basis = BasisSet::build("STO-3G", mol).expect("basis");
        Vv10::new(&ctx, mol, &basis, parameters, settings)
            .expect("vv10")
            .evaluate(&ctx, &density)
            .expect("evaluate")
            .energy
    };
    let settings = grid(40, 17);
    let at_rest = energy_of(&reference, settings);
    let shifted = energy_of(
        &hydrogen_cluster(&|r| [r[0] + 3.7, r[1] - 1.2, r[2] + 0.45]),
        settings,
    );
    println!("E_c^VV10(H4): at rest {at_rest:.12}, translated {shifted:.12}");
    assert!(
        (shifted - at_rest).abs() < 1e-11,
        "translation: {:e}",
        shifted - at_rest
    );

    // A rotation by 0.7 rad about (1, 2, 2)/3. The angular rule is not
    // invariant under it, so the energy moves by the angular quadrature
    // error, and by less on a finer rule.
    let (axis, angle) = ([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], 0.7_f64);
    let rotate = move |r: [f64; 3]| {
        let (s, c) = angle.sin_cos();
        let dot = axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2];
        let cross = [
            axis[1] * r[2] - axis[2] * r[1],
            axis[2] * r[0] - axis[0] * r[2],
            axis[0] * r[1] - axis[1] * r[0],
        ];
        [0, 1, 2].map(|k| r[k] * c + cross[k] * s + axis[k] * dot * (1.0 - c))
    };
    let turned_molecule = hydrogen_cluster(&rotate);
    let mut defects = Vec::new();
    for degree in [11, 17, 29] {
        let settings = grid(24, degree);
        let defect =
            (energy_of(&turned_molecule, settings) - energy_of(&reference, settings)).abs();
        println!("rotation, angular degree {degree}: |ΔE| = {defect:.2e}");
        defects.push(defect);
    }
    assert!(
        defects[0] < 5e-6 && defects[1] < 5e-6 && defects[2] < 1e-7,
        "{defects:?}"
    );

    // Convergence with the grid, on the first two atoms alone (the double
    // sum on the reference grid is the cost of this test), against (70, 29).
    let pair = Molecule::new(reference.atoms[..2].to_vec(), 0, 1).expect("pair");
    let pair_basis = BasisSet::build("STO-3G", &pair).expect("basis");
    let pair_density = scf_density(&pair, &pair_basis);
    let pair_energy = |radial, degree| {
        Vv10::new(&ctx, &pair, &pair_basis, parameters, grid(radial, degree))
            .expect("vv10")
            .evaluate(&ctx, &pair_density)
            .expect("evaluate")
            .energy
    };
    let finest = pair_energy(70, 29);
    let table = [
        ((16, 17), 1e-4),
        ((24, 9), 1e-4),
        ((24, 17), 1e-5),
        ((40, 17), 2e-6),
        ((40, 23), 2e-7),
        ((50, 29), 2e-8),
    ];
    for ((radial, degree), bound) in table {
        let e = (pair_energy(radial, degree) - finest).abs();
        println!("grid ({radial}, {degree}): |E − E(70, 29)| = {e:.2e}");
        assert!(e < bound, "grid ({radial}, {degree}): {e:e}");
    }
}

/// The double sum writes each outer point's sums to its own slot and folds
/// serially: the energy and the matrix are the same bits on any thread count.
#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let (mol, basis) = helium_hydride();
    let density = scf_density(&mol, &basis);
    let vv = Vv10::new(
        &ctx,
        &mol,
        &basis,
        Parameters::new(6.0, 0.01).unwrap(),
        grid(20, 7),
    )
    .expect("vv10");
    let reference = vv.evaluate(&ctx, &density).expect("evaluate");
    for threads in [1, 2, 7] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let value = pool.install(|| vv.evaluate(&ctx, &density).expect("evaluate"));
        assert_eq!(
            value.energy.to_bits(),
            reference.energy.to_bits(),
            "{threads} threads"
        );
        assert!(
            value
                .potential
                .as_slice()
                .iter()
                .zip(reference.potential.as_slice())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{threads} threads"
        );
    }
}

/// Malformed input, the size ceiling, memory and cancellation.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one list of refusals, each a few lines; splitting it would hide that it is complete"
)]
fn refusals() {
    let ctx = Ctx::new();
    for (b, c) in [
        (0.0, 0.01),
        (-6.0, 0.01),
        (6.0, 0.0),
        (f64::NAN, 0.01),
        (6.0, f64::INFINITY),
    ] {
        assert!(matches!(
            Parameters::new(b, c),
            Err(QError::InvalidInput { .. })
        ));
    }
    let parameters = Parameters::new(6.0, 0.01).unwrap();
    assert!((parameters.b() - 6.0).abs() < 1e-16 && (parameters.c() - 0.01).abs() < 1e-16);

    let (points, weights, density, gamma) = scatter(8, 1);
    let samples = Samples {
        points: &points,
        weights: &weights,
        density: &density,
        gradient_squared: &gamma,
    };
    // Mismatched lengths, a non-finite value, a negative squared gradient.
    let short = Samples {
        weights: &weights[..7],
        ..samples
    };
    assert!(matches!(
        nonlocal::run(&ctx, parameters, &short),
        Err(QError::InvalidInput { .. })
    ));
    let mut bad = density.clone();
    bad[2] = f64::NAN;
    let nan = Samples {
        density: &bad,
        ..samples
    };
    assert!(matches!(
        nonlocal::run(&ctx, parameters, &nan),
        Err(QError::InvalidInput { .. })
    ));
    let mut negative = gamma.clone();
    negative[1] = -1e-3;
    let neg = Samples {
        gradient_squared: &negative,
        ..samples
    };
    assert!(matches!(
        nonlocal::run(&ctx, parameters, &neg),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        nonlocal::c6(&ctx, -1.0, &samples, &samples),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        nonlocal::interaction(&ctx, parameters, &samples, &short),
        Err(QError::InvalidInput { .. })
    ));

    // The ceiling on the double sum: one point more than it accepts.
    let many = MAX_POINTS + 1;
    let (points, ones) = (vec![[0.0; 3]; many], vec![1.0; many]);
    let over = Samples {
        points: &points,
        weights: &ones,
        density: &ones,
        gradient_squared: &ones,
    };
    assert!(matches!(
        nonlocal::run(&ctx, parameters, &over),
        Err(QError::Unsupported { .. })
    ));

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        nonlocal::run(&cancelled, parameters, &samples),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        nonlocal::c6(&cancelled, 0.01, &samples, &samples),
        Err(QError::Cancelled { .. })
    ));

    let (mol, basis) = helium_hydride();
    assert!(matches!(
        Vv10::new(&cancelled, &mol, &basis, parameters, grid(20, 7)),
        Err(QError::Cancelled { .. })
    ));
    // The basis table of a (60, 29) grid does not fit in 1 MiB.
    let small = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        Vv10::new(&small, &mol, &basis, parameters, grid(60, 29)),
        Err(QError::MemoryExceeded { .. })
    ));
    // More grid points than the ceiling.
    let dense = GridSettings {
        radial: 400,
        angular_degree: 41,
        prune: false,
    };
    assert!(matches!(
        Vv10::new(&ctx, &mol, &basis, parameters, dense),
        Err(QError::Unsupported { .. })
    ));

    let vv = Vv10::new(&ctx, &mol, &basis, parameters, grid(20, 7)).expect("vv10");
    let n = basis.n_functions();
    assert!(matches!(
        vv.evaluate(&ctx, &Matrix::zeros(n + 1, n + 1)),
        Err(QError::InvalidInput { .. })
    ));
    let mut skew = Matrix::zeros(n, n);
    skew.set(0, 1, 0.3);
    assert!(matches!(
        vv.evaluate(&ctx, &skew),
        Err(QError::InvalidInput { .. })
    ));
    let mut infinite = Matrix::zeros(n, n);
    infinite.set(0, 0, f64::INFINITY);
    assert!(matches!(
        vv.evaluate(&ctx, &infinite),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        vv.evaluate(&cancelled, &Matrix::zeros(n, n)),
        Err(QError::Cancelled { .. })
    ));
}
