//! The pieces of periodic Kohn–Sham against references that do not share
//! their code: the Bloch functions on the grid against the molecular
//! evaluation and against the analytic lattice sums, the quadrature of a
//! density against the electron count and a closed form, the matrices
//! against finite differences of the energy, and the hybrid energy against
//! its parts.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::b3lyp::{B3lyp, Lyp, b88_gradient_only};
use qemicore_dft::functional::lda::{Slater, Svwn, VwnCorrelation};
use qemicore_dft::functional::pbe::{Pbe, Pbe0, PbeExchange};
use qemicore_dft::functional::{DENSITY_CUTOFF, Density, Functional};
use qemicore_gbloch::grid::{self, Grid};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::{C, CMatrix, Cell, KPoints, Settings, fitting, overlap, rhf, xc};
use qemicore_mol::Point;

fn loose() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-9,
        ..Settings::default()
    }
}

/// A deterministic stream of numbers in `[−1, 1)`.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}

/// A Hermitian matrix of order `n` with entries of order one.
fn hermitian(stream: &mut Stream, n: usize) -> CMatrix {
    let mut out = CMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = if i == j {
                C::real(stream.next())
            } else {
                C::new(stream.next(), stream.next())
            };
            out.set(i, j, value);
            out.set(j, i, value.conj());
        }
    }
    out
}

/// In a cell so large that no image reaches the molecule, the Bloch
/// functions at Γ are the molecular basis functions, values and gradients,
/// with d shells and the spherical transformation: against
/// `qemicore_dft::basis_eval`.
#[test]
fn bloch_functions_at_gamma_are_the_molecular_functions_in_a_large_cell() {
    let ctx = Ctx::new();
    let atoms = [
        (8, [20.0, 20.3, 19.6]),
        (1, [20.0, 21.73, 20.71]),
        (1, [20.0, 18.87, 20.71]),
    ];
    let crystal = crystal(cube(40.0), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "cc-pVDZ", JKFIT).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    let grid = grid::run(&ctx, &cell, coarse_grid(16, 9)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-13).expect("sample");
    let basis = BasisSet::build("cc-pVDZ", &molecule(&atoms)).expect("basis");
    assert!(basis.shells.iter().any(|s| s.l == 2 && s.pure));
    let points: Vec<Point> = grid
        .points
        .iter()
        .map(|p| Point::bohr(p[0], p[1], p[2]))
        .collect();
    let reference =
        qemicore_dft::basis_eval::evaluate(&ctx, &basis, &points, true).expect("molecular");
    let (mut worst_value, mut worst_gradient, mut largest) = (0.0_f64, 0.0_f64, 0.0_f64);
    for p in 0..grid.len() {
        for mu in 0..basis.n_functions() {
            let value = sampled.value(p, 0, mu);
            let gradient = sampled.gradient(p, 0, mu);
            let expected = reference.gradient(p, mu);
            worst_value = worst_value.max((value.re - reference.row(p)[mu]).abs() + value.im.abs());
            largest = largest.max(value.re.abs());
            for axis in 0..3 {
                worst_gradient = worst_gradient
                    .max((gradient[axis].re - expected[axis]).abs() + gradient[axis].im.abs());
            }
        }
    }
    println!(
        "{} points × {} functions: values within {worst_value:.1e}, gradients within \
         {worst_gradient:.1e} (largest value {largest:.2}); tails {:.1e}, {:.1e}",
        grid.len(),
        basis.n_functions(),
        sampled.value_tail,
        sampled.gradient_tail
    );
    assert!(largest > 1.0);
    // The tightest oxygen primitive has a slope of several thousand.
    assert!(worst_value < 1e-12 && worst_gradient < 1e-9);
}

/// On a mesh with complex phases: `φ_k(r + T) = e^{ik·T} φ_k(r)`, and the
/// quadrature of `φ*_μk φ_νk` and of `½ ∇φ*_μk · ∇φ_νk` over the cell are the
/// analytic lattice sums `S(k)` and `T(k)` of `qemicore_gbloch::overlap`. The
/// second is the kinetic energy by parts, which holds because the product is
/// periodic; it tests the gradients and their phases.
#[test]
fn bloch_functions_carry_their_phase_and_integrate_to_the_lattice_sums() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 2])).expect("mesh");
    let grid = grid::run(&ctx, &cell, coarse_grid(60, 29)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-12).expect("sample");
    assert!(sampled.value_tail < 1e-9 && sampled.gradient_tail < 1e-9);

    // The same points displaced by a lattice vector.
    let t = [0, 1, 2].map(|c| SKEW[0][c] - 2.0 * SKEW[2][c]);
    let moved = Grid {
        points: grid
            .points
            .iter()
            .map(|p| [p[0] + t[0], p[1] + t[1], p[2] + t[2]])
            .collect(),
        ..grid.clone()
    };
    let shifted = xc::sample(&ctx, &cell, &kpoints, &moved, true, 1e-12).expect("sample");
    let (nk, n) = (kpoints.len(), 3);
    let (mut worst_phase, mut complex) = (0.0_f64, 0.0_f64);
    for p in (0..grid.len()).step_by(37) {
        for (k, kvec) in kpoints.cartesian().iter().enumerate() {
            let angle = kvec[0] * t[0] + kvec[1] * t[1] + kvec[2] * t[2];
            let factor = C::new(angle.cos(), angle.sin());
            for mu in 0..n {
                let expected = factor * sampled.value(p, k, mu);
                worst_phase = worst_phase.max((shifted.value(p, k, mu) - expected).abs());
                complex = complex.max(sampled.value(p, k, mu).im.abs());
                for axis in 0..3 {
                    let expected = factor * sampled.gradient(p, k, mu)[axis];
                    worst_phase =
                        worst_phase.max((shifted.gradient(p, k, mu)[axis] - expected).abs());
                }
            }
        }
    }
    println!("Bloch condition within {worst_phase:.1e}; largest imaginary part {complex:.2}");
    assert!(complex > 1e-2, "the functions are real; nothing tested");
    assert!(worst_phase < 1e-9);

    let one = overlap::run(&ctx, &cell, &kpoints, &Settings::default()).expect("overlap");
    let (mut worst_overlap, mut worst_kinetic) = (0.0_f64, 0.0_f64);
    for k in 0..nk {
        for mu in 0..n {
            for nu in 0..n {
                let (mut s, mut kinetic) = (C::ZERO, C::ZERO);
                for (p, &w) in grid.weights.iter().enumerate() {
                    s += (sampled.value(p, k, mu).conj() * sampled.value(p, k, nu)).scale(w);
                    let (a, b) = (sampled.gradient(p, k, mu), sampled.gradient(p, k, nu));
                    for axis in 0..3 {
                        kinetic += (a[axis].conj() * b[axis]).scale(0.5 * w);
                    }
                }
                worst_overlap = worst_overlap.max((s - one.overlap[k].get(mu, nu)).abs());
                worst_kinetic = worst_kinetic.max((kinetic - one.kinetic[k].get(mu, nu)).abs());
            }
        }
    }
    println!("quadrature of S(k) within {worst_overlap:.1e}, of T(k) within {worst_kinetic:.1e}");
    assert!(worst_overlap < 5e-5, "{worst_overlap:e}");
    assert!(worst_kinetic < 5e-5, "{worst_kinetic:e}");
}

/// A converged periodic Hartree–Fock density on a mesh, on three grids: the
/// quadrature recovers the electrons of the cell better at each level, the
/// density is real, and the energy the assembly returns is the direct sum
/// `Σ w e(ρ, |∇ρ|²)` written here.
#[test]
fn the_density_integrates_to_the_electron_count_and_the_energy_is_the_direct_sum() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = Settings {
        convergence: 1e-9,
        ..Settings::default()
    };
    let state = rhf::run(&ctx, &cell, &kpoints, &settings).expect("RHF");
    assert!((state.electrons - 4.0).abs() < 1e-10);
    let mut errors = Vec::new();
    for degree in [17, 29, 41] {
        let grid = grid::run(&ctx, &cell, coarse_grid(60, degree)).expect("grid");
        let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-10).expect("sample");
        let field = xc::density(&ctx, &sampled, &state.density).expect("density");
        let electrons = grid.integrate(&field.density);
        let functionals: [&dyn Functional; 2] = [&Svwn, &Pbe];
        let mut energies = Vec::new();
        for functional in functionals {
            let value = xc::run(&ctx, functional, &sampled, &state.density).expect("xc");
            let mut direct = 0.0;
            for ((&rho, g), &w) in field.density.iter().zip(&field.gradient).zip(&grid.weights) {
                if rho >= DENSITY_CUTOFF {
                    let sigma = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                    direct += w * functional.evaluate(&Density::restricted(rho, sigma)).e;
                }
            }
            assert!(
                (value.energy - direct).abs() < 1e-12,
                "{}: {} against {direct}",
                functional.name(),
                value.energy
            );
            assert!((value.electrons - electrons).abs() < 1e-12);
            assert!(value.active > grid.len() / 2 && value.active <= grid.len());
            energies.push(value.energy);
        }
        println!(
            "degree {degree}: {:6} points, ∫ρ − N = {:+.2e}, |Im ρ| ≤ {:.1e}, E_xc SVWN \
             {:.8}, PBE {:.8}",
            grid.len(),
            electrons - 4.0,
            field.imaginary,
            energies[0],
            energies[1]
        );
        assert!(field.imaginary < 1e-15);
        assert!(field.density.iter().all(|r| *r > -1e-12));
        errors.push((electrons - 4.0).abs());
    }
    assert!(errors[0] < 2e-3 && errors[1] < 2e-4 && errors[2] < 5e-5);
    assert!(errors[1] < errors[0] && errors[2] < errors[1]);
}

/// A nearly uniform density: one diffuse s function per small cubic cell,
/// whose Bloch sum at Γ is constant to a few parts in a billion. The Slater
/// exchange energy per cell of two electrons in the volume `Ω` is the closed
/// form `−(3/4)(3/π)^{1/3} N^{4/3} Ω^{−1/3}`.
#[test]
fn slater_exchange_of_a_nearly_uniform_density_is_the_closed_form() {
    use qemicore_basis::Shell;
    let ctx = Ctx::new();
    let l = 4.0;
    let atoms = [(2, [0.3, 0.4, 0.5])];
    let crystal = crystal(cube(l), &atoms);
    let centre = Point::bohr(0.3, 0.4, 0.5);
    // α L² = 0.5: the relative ripple of the lattice sum is 6 e^{−π²/αL²}.
    let basis = BasisSet {
        shells: vec![Shell::new(0, vec![0.5 / (l * l)], &[1.0], centre, 0).expect("s")],
        name: "one diffuse s function".into(),
    };
    let cell =
        Cell::from_basis_sets(&ctx, &crystal, 0, basis, compact_auxiliary(&atoms)).expect("cell");
    let kpoints = KPoints::gamma(&ctx, &cell).expect("gamma");
    let grid = grid::run(&ctx, &cell, coarse_grid(40, 29)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-12).expect("sample");
    // Two electrons in the one band: P = 2/S, with S from the quadrature's
    // own companion, the analytic lattice sum.
    let one = overlap::run(&ctx, &cell, &kpoints, &Settings::default()).expect("overlap");
    let mut p = CMatrix::zeros(1, 1);
    p.set(0, 0, C::real(2.0 / one.overlap[0].get(0, 0).re));
    let densities = vec![p];
    let field = xc::density(&ctx, &sampled, &densities).expect("density");
    let uniform = 2.0 / cell.volume();
    let ripple = field
        .density
        .iter()
        .fold(0.0_f64, |m, r| m.max((r / uniform - 1.0).abs()));
    let steepest = field
        .gradient
        .iter()
        .flatten()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    let value = xc::run(&ctx, &Slater, &sampled, &densities).expect("Slater");
    let closed = -0.75 * (3.0 / PI).cbrt() * 2.0_f64.powf(4.0 / 3.0) / cell.volume().cbrt();
    let ones = vec![1.0; grid.len()];
    let volume = grid.integrate(&ones) / cell.volume() - 1.0;
    println!(
        "ripple {ripple:.1e}, |∇ρ| ≤ {steepest:.1e}, {} images; E_x {:.9} against {closed:.9} \
         ({:+.1e} relative; the quadrature of the volume is off by {volume:+.1e})",
        sampled.images,
        value.energy,
        value.energy / closed - 1.0
    );
    assert!(ripple < 1e-7 && steepest < 1e-8);
    assert!(
        sampled.images > 300,
        "the lattice sum is short; nothing tested"
    );
    // The integrand is constant, so the error is that of the cell volume.
    assert!((value.energy / closed - 1.0).abs() < 1e-3);
    assert!((value.energy / closed - 1.0 - volume).abs() < 1e-7);
    assert!((value.electrons / 2.0 - 1.0 - volume).abs() < 1e-7);
}

/// `δE_xc = (1/N_k) Σ_k Re tr[V(k) δP(k)]` for Hermitian changes of the
/// density at k-points with complex matrices, by central differences; the
/// matrices are Hermitian and `V(−k) = V(k)*`.
#[test]
fn the_matrices_are_the_derivative_of_the_energy() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let state = rhf::run(&ctx, &cell, &kpoints, &loose()).expect("RHF");
    let grid = grid::run(&ctx, &cell, coarse_grid(30, 17)).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-9).expect("sample");
    let mut stream = Stream(11);
    let nk = kpoints.len();
    let direction: Vec<CMatrix> = (0..nk).map(|_| hermitian(&mut stream, 3)).collect();
    let step = 1e-4;
    let displaced = |sign: f64| -> Vec<CMatrix> {
        state
            .density
            .iter()
            .zip(&direction)
            .map(|(p, d)| p.add_scaled(sign * step, d))
            .collect()
    };
    let functionals: [&dyn Functional; 3] = [&Svwn, &Pbe, &B3lyp];
    for functional in functionals {
        let value = xc::run(&ctx, functional, &sampled, &state.density).expect("xc");
        let plus = xc::run(&ctx, functional, &sampled, &displaced(1.0)).expect("xc");
        let minus = xc::run(&ctx, functional, &sampled, &displaced(-1.0)).expect("xc");
        let numerical = (plus.energy - minus.energy) / (2.0 * step);
        let analytic: f64 = value
            .potential
            .iter()
            .zip(&direction)
            .map(|(v, d)| v.trace_product(d) / nk as f64)
            .sum();
        println!(
            "{:10}: dE {numerical:+.9} against tr V δP {analytic:+.9} ({:+.1e})",
            functional.name(),
            numerical - analytic
        );
        assert!(
            analytic.abs() > 1e-2,
            "the direction is orthogonal; nothing tested"
        );
        assert!((numerical - analytic).abs() < 1e-7 * analytic.abs().max(1.0));
        let mut reversal = 0.0_f64;
        for (a, b) in value.potential[1]
            .as_slice()
            .iter()
            .zip(value.potential[2].as_slice())
        {
            reversal = reversal.max((*a - b.conj()).abs());
        }
        assert!(reversal < 1e-12, "V(−k) differs from V(k)* by {reversal:e}");
        assert!(
            value
                .potential
                .iter()
                .all(|v| v.anti_hermitian_norm() == 0.0)
        );
        assert!(
            value.potential[1]
                .as_slice()
                .iter()
                .any(|v| v.im.abs() > 1e-4),
            "V(k) is real; nothing tested"
        );
    }
}

/// The hybrid energy functionals at a fixed density, from parts computed
/// through different functional objects and through the Hartree–Fock module:
/// `E_PBE0 = E_PBE + ¼ (E_x^HF − E_x^PBE)`, and B3LYP from Hartree, a fifth
/// of the exact exchange and its four semilocal components.
#[test]
fn a_hybrid_energy_is_the_sum_of_its_independently_computed_parts() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose();
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        value_threshold: 1e-8,
        ..KsSettings::default()
    };
    let prepared = rks::prepare(&ctx, &cell, &kpoints, &Pbe0, &settings, &ks).expect("prepare");
    let (one, fitted, sampled) = (&prepared.one_electron, &prepared.fitted, &prepared.sampled);
    // A density that is self-consistent for none of the functionals below.
    let density = rhf::solve(&ctx, &cell, &kpoints, one, fitted, &settings)
        .expect("RHF")
        .density;
    let at = |f: &dyn Functional| {
        rks::energies(&ctx, &cell, &kpoints, f, &prepared, &density).expect("energies")
    };
    let semilocal = |f: &dyn Functional| {
        xc::run(&ctx, f, sampled, &density)
            .expect("semilocal")
            .energy
    };
    let hartree_fock = rhf::energies(&ctx, &cell, &kpoints, one, fitted, &density).expect("HF");
    let hartree = at(&Nothing(0.0));
    assert_eq!(hartree.exchange.to_bits(), 0, "exactly zero: never built");
    assert_eq!(hartree.added.to_bits(), 0, "exactly zero: never built");
    assert!((hartree.total - (hartree_fock.total - hartree_fock.exchange)).abs() < 1e-12);

    let (pbe, pbe0) = (at(&Pbe), at(&Pbe0));
    let assembled = pbe.total + 0.25 * (hartree_fock.exchange - semilocal(&PbeExchange));
    println!(
        "PBE0 {:.12} against E_PBE + ¼(E_x^HF − E_x^PBE) = {assembled:.12} ({:+.1e}); \
         E_x^HF {:.8}, E_x^PBE {:.8}",
        pbe0.total,
        pbe0.total - assembled,
        hartree_fock.exchange,
        semilocal(&PbeExchange)
    );
    assert!((pbe0.total - assembled).abs() < 1e-12);
    assert!((pbe0.exchange - 0.25 * hartree_fock.exchange).abs() < 1e-14);
    assert!((hartree_fock.exchange - semilocal(&PbeExchange)).abs() > 1e-3);

    let b3lyp = at(&B3lyp);
    let parts = 0.8 * semilocal(&Slater)
        + 0.72 * semilocal(&b88_gradient_only())
        + 0.19 * semilocal(&VwnCorrelation)
        + 0.81 * semilocal(&Lyp);
    let assembled = hartree.total + 0.2 * hartree_fock.exchange + parts;
    println!(
        "B3LYP {:.12} against its parts {assembled:.12} ({:+.1e})",
        b3lyp.total,
        b3lyp.total - assembled
    );
    assert!((b3lyp.total - assembled).abs() < 1e-12);
    assert!((b3lyp.added - parts).abs() < 1e-12);
}

/// With no semilocal part and all of the exchange the cycle is Hartree–Fock,
/// bit for bit; with none of it, it is the Hartree cycle, whose exchange is
/// never built and whose energy is the molecular Hartree energy in the limit
/// of a large cell.
#[test]
fn an_empty_functional_gives_hartree_fock_and_hartree() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([2, 1, 1])).expect("mesh");
    let settings = loose();
    let ks = KsSettings {
        grid: coarse_grid(16, 9),
        value_threshold: 1e-7,
        ..KsSettings::default()
    };
    let all = Nothing(1.0);
    let prepared = rks::prepare(&ctx, &cell, &kpoints, &all, &settings, &ks).expect("prepare");
    let (one, fitted) = (&prepared.one_electron, &prepared.fitted);
    let reference = rhf::solve(&ctx, &cell, &kpoints, one, fitted, &settings).expect("RHF");
    let same = rks::solve(&ctx, &cell, &kpoints, &all, &prepared, &settings).expect("c = 1");
    assert_eq!(same.energy_xc.to_bits(), 0, "exactly zero: never built");
    assert_eq!(
        same.state.energy_total.to_bits(),
        reference.energy_total.to_bits()
    );
    assert_eq!(same.state.history, reference.history);
    assert_eq!(same.state.fock, reference.fock);
    assert_eq!(same.state.orbital_energies, reference.orbital_energies);
    assert!(reference.history.len() > 2);
    assert!((same.electrons_on_grid - 4.0).abs() < 0.1);

    let none =
        rks::solve(&ctx, &cell, &kpoints, &Nothing(0.0), &prepared, &settings).expect("c = 0");
    let s = &none.state;
    assert_eq!(s.energy_exchange.to_bits(), 0, "exactly zero: never built");
    let sum = s.energy_kinetic
        + s.energy_nuclear_attraction
        + s.energy_coulomb
        + s.energy_nuclear_repulsion;
    assert!((s.energy_total - sum).abs() < 1e-13);
    assert!(
        s.energy_total > reference.energy_total + 0.5,
        "exchange lowers the energy"
    );

    // The molecular Hartree cycle, through the molecular driver with the
    // same empty functional, against H2 in a 16 Bohr cell. The tolerance is
    // the charge of the fit residual (see `ks_molecular_limit.rs`).
    let atoms = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    let level = coarse_grid(16, 9);
    let molecular = molecular_ks(&atoms, "STO-3G", Box::new(Nothing(0.0)), level).energy_total;
    let l = 16.0;
    let shifted: Vec<(u32, [f64; 3])> = atoms
        .iter()
        .map(|&(z, r)| (z, [r[0] + 0.37 * l, r[1] + 0.41 * l, r[2] + 0.45 * l]))
        .collect();
    let crystal = common::crystal(cube(l), &shifted);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let settings = Settings {
        eta: 0.1,
        ..Settings::default()
    };
    let one = overlap::run(&ctx, &cell, &gamma, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &gamma, &one, &settings).expect("fit");
    let grid = grid::run(&ctx, &cell, level).expect("grid");
    let sampled = xc::sample(&ctx, &cell, &gamma, &grid, false, 1e-8).expect("sample");
    let prepared = rks::Prepared {
        one_electron: one,
        fitted,
        grid,
        sampled,
    };
    let periodic = rks::solve(&ctx, &cell, &gamma, &Nothing(0.0), &prepared, &settings)
        .expect("Hartree")
        .state
        .energy_total;
    println!(
        "Hartree only: periodic {periodic:.10}, molecular {molecular:.10} ({:+.2e})",
        periodic - molecular
    );
    assert!((periodic - molecular).abs() < 6e-6);
}

/// The values recomputed a batch of points at a time are the stored values:
/// the functions themselves, the density, and the energy and matrices of a
/// restricted and of a polarised evaluation, on a mesh with complex phases,
/// all to the bit. The budget is small enough to cut the grid into many
/// batches, so the sums that run across batches are the ones compared.
#[test]
fn a_direct_evaluation_is_the_stored_one_to_the_bit() {
    let ctx = Ctx::new();
    let crystal = crystal(SKEW, &h2_he());
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 2])).expect("mesh");
    let grid = grid::run(&ctx, &cell, coarse_grid(40, 17)).expect("grid");
    let (nk, n) = (kpoints.len(), cell.basis().n_functions());
    let stored = xc::sample(&ctx, &cell, &kpoints, &grid, true, 1e-12).expect("stored");
    let direct = xc::sample_direct(&ctx, &cell, &kpoints, &grid, true, 1e-12).expect("direct");
    assert!(stored.stored() && !direct.stored());
    assert_eq!(direct.images, stored.images);
    assert_eq!(direct.value_tail.to_bits(), stored.value_tail.to_bits());
    assert!(direct.table_bytes <= stored.table_bytes);
    for point in (0..grid.len()).step_by(97) {
        for k in 0..nk {
            for mu in 0..n {
                assert_eq!(direct.value(point, k, mu), stored.value(point, k, mu));
                assert_eq!(direct.gradient(point, k, mu), stored.gradient(point, k, mu));
            }
        }
    }

    let mut stream = Stream(11);
    let alpha: Vec<CMatrix> = (0..nk).map(|_| hermitian(&mut stream, n)).collect();
    let beta: Vec<CMatrix> = (0..nk).map(|_| hermitian(&mut stream, n)).collect();
    // What an evaluation reserves beside the values, and room for a few
    // parallel chunks of them: the grid is cut into many batches.
    let fixed = (grid.len() * 160 + 4 * 16 * nk * n * n) as u64;
    let chunk = (16 * 128 * nk * n * 4) as u64;
    assert!(stored.table_bytes > 8 * chunk);
    let tight = Ctx::new().with_memory_limit(fixed + 3 * chunk + (2 << 20));

    let bits = |m: &[CMatrix]| -> Vec<(u64, u64)> {
        m.iter()
            .flat_map(|m| {
                m.as_slice()
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
            })
            .collect()
    };
    let field = xc::density(&ctx, &stored, &alpha).expect("density");
    let again = xc::density(&tight, &direct, &alpha).expect("density");
    assert_eq!(field, again);
    for functional in [&Pbe as &dyn Functional, &Svwn] {
        let a = xc::run(&ctx, functional, &stored, &alpha).expect("stored");
        let b = xc::run(&tight, functional, &direct, &alpha).expect("direct");
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        assert_eq!(a.electrons.to_bits(), b.electrons.to_bits());
        assert_eq!(a.imaginary.to_bits(), b.imaginary.to_bits());
        assert_eq!(a.active, b.active);
        assert_eq!(bits(&a.potential), bits(&b.potential));
        let a = xc::run_polarized(&ctx, functional, &stored, &alpha, &beta).expect("stored");
        let b = xc::run_polarized(&tight, functional, &direct, &alpha, &beta).expect("direct");
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        assert_eq!(a.electrons.to_bits(), b.electrons.to_bits());
        assert_eq!(bits(&a.potential_alpha), bits(&b.potential_alpha));
        assert_eq!(bits(&a.potential_beta), bits(&b.potential_beta));
    }
    assert_eq!(tight.memory().used(), 0);

    // The budget decides which of the two a job gets, and nothing else.
    let roomy = xc::sample_admitted(&ctx, &cell, &kpoints, &grid, true, 1e-12, 0).expect("roomy");
    assert!(roomy.stored());
    let short = Ctx::new().with_memory_limit(stored.table_bytes - 1);
    let lean = xc::sample_admitted(&short, &cell, &kpoints, &grid, true, 1e-12, 0).expect("lean");
    assert!(!lean.stored());
    // What the caller already holds counts against the same budget.
    let exact = Ctx::new().with_memory_limit(stored.table_bytes + 4096);
    let fits =
        xc::sample_admitted(&exact, &cell, &kpoints, &grid, true, 1e-12, 4096).expect("fits");
    assert!(fits.stored());
    let over =
        xc::sample_admitted(&exact, &cell, &kpoints, &grid, true, 1e-12, 4097).expect("over");
    assert!(!over.stored());
}
