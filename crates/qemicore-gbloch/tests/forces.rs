//! Finite-difference forces of the Gaussian Bloch route.
//!
//! The references, none of them the driver itself:
//!
//! - translational invariance: moving every atom of the crystal together
//!   leaves the energy unchanged, so the forces sum to zero. The driver never
//!   uses that; each component is an independent difference, and the sum
//!   measures the noise of the truncations;
//! - point symmetry: on a site of `mmm` symmetry a force vanishes, and the
//!   two atoms of a molecule centred on such a site feel opposite forces;
//! - the molecular code: one molecule in a growing cubic cell at Γ against
//!   the analytic gradient of `qemicore_scf`, Hartree–Fock closed-shell
//!   (H2 at 1.4 Bohr) and broken-symmetry UHF (H2 stretched to 3 Bohr). The
//!   difference has two parts, both computed from the molecular code alone:
//!   the density fit, which the periodic route uses and the analytic
//!   gradient does not (the difference of the molecular fitted energies),
//!   and the derivative of the image law of `molecular_limit.rs`,
//!   `E(L) = E_mol − (2π/3)(Ω_α + Ω_β)/L³`, so
//!   `F(L) = F_mol + (2π/3L³) d(Ω_α + Ω_β)/dR`, with the spreads `Ω_σ` of the
//!   molecular orbitals differentiated by central differences. What is left
//!   must fall faster than `L⁻³`;
//! - Taylor's theorem: the Richardson extrapolation at a large step equals a
//!   central difference at a small one, which the uncorrected large step does
//!   not.

mod common;

use std::f64::consts::PI;

use common::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_gbloch::forces::{self, Differentiated, ForcesResult, Method, Stencil};
use qemicore_gbloch::rks::KsSettings;
use qemicore_gbloch::uhf::Spin;
use qemicore_gbloch::{Cell, KPoints, Occupations, Settings, fitting};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::stability::{Classes, StabilityMode, StabilitySettings};
use qemicore_tensor::dense::Matrix;

/// Default thresholds, a soft range separation for roomy cells, and the
/// convergence the driver requires.
fn settings() -> Settings {
    Settings {
        eta: 0.1,
        convergence: 1e-9,
        ..Settings::default()
    }
}

fn two_point(step: f64) -> Stencil {
    Stencil {
        step,
        richardson: false,
    }
}

fn largest(forces: &[[f64; 3]]) -> f64 {
    forces.iter().flatten().fold(0.0_f64, |m, f| m.max(f.abs()))
}

fn net(result: &ForcesResult) -> f64 {
    result.net_force.iter().fold(0.0_f64, |m, f| m.max(f.abs()))
}

/// The H2 + He cell of [`SKEW`] at twice its size: no point symmetry, so no
/// component vanishes by symmetry and the net force tests invariance alone.
#[test]
fn forces_on_a_cell_without_symmetry_sum_to_zero() {
    let ctx = Ctx::new();
    let atoms: Vec<(u32, [f64; 3])> = h2_he()
        .iter()
        .map(|&(z, r)| (z, r.map(|x| 2.0 * x)))
        .collect();
    let crystal = crystal(SKEW.map(|v| v.map(|x| 2.0 * x)), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let result = forces::run(
        &ctx,
        &cell,
        &gamma,
        Method::Rhf,
        &settings(),
        two_point(5e-3),
    )
    .expect("forces");
    println!(
        "skew: forces {:?} net {:?} worst residual {:.1e}",
        result.forces, result.net_force, result.worst_residual
    );
    assert_eq!(result.evaluations, 1 + 6 * 3);
    assert_eq!(result.differentiated, Differentiated::Energy);
    assert!(result.error_estimate.is_none());
    assert!(result.worst_residual < 1e-9);
    assert!(largest(&result.forces) > 0.1);
    // Measured 1.1e-10 against forces of 0.1.
    assert!(net(&result) < 1e-8, "{:?}", result.net_force);
}

/// H2 centred on the origin along `z` and He at the body centre of an
/// orthorhombic cell: both centres have `mmm` site symmetry, so every force
/// on He and every transverse force vanishes, and the two hydrogens feel
/// opposite forces along the bond. Kohn–Sham, so the grid moves with the
/// atoms.
#[test]
fn forces_vanish_where_the_site_symmetry_says_with_kohn_sham() {
    let ctx = Ctx::new();
    let v = [[9.0, 0.0, 0.0], [0.0, 9.5, 0.0], [0.0, 0.0, 10.0]];
    let atoms = [
        (1, [0.0, 0.0, -0.75]),
        (1, [0.0, 0.0, 0.75]),
        (2, [4.5, 4.75, 5.0]),
    ];
    let crystal = crystal(v, &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let ks = KsSettings {
        grid: coarse_grid(30, 17),
        ..KsSettings::default()
    };
    let method = Method::Rks {
        functional: &Pbe,
        ks,
    };
    let result =
        forces::run(&ctx, &cell, &gamma, method, &settings(), two_point(5e-3)).expect("forces");
    println!("PBE: forces {:?}", result.forces);
    let f = &result.forces;
    // Measured: at most 2.7e-11 on the grid of degree 17.
    for (atom, axis) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)] {
        assert!(f[atom][axis].abs() < 1e-9, "atom {atom} axis {axis}");
    }
    assert!((f[0][2] + f[1][2]).abs() < 1e-9);
    // The bond is stretched beyond the PBE minimum: the atoms are pulled in.
    assert!(f[0][2] > 0.01 && f[1][2] < -0.01);
}

/// The force on a molecule in a cubic cell of edge `l`, off-centre, with
/// `stencil`; atom 1 sits `r` Bohr along `z` from atom 0.
fn boxed(
    r: f64,
    l: f64,
    method: Method<'_>,
    settings: &Settings,
    stencil: Stencil,
) -> ForcesResult {
    let ctx = Ctx::new();
    let origin = [0.37 * l, 0.41 * l, 0.45 * l];
    let atoms = [(1, origin), (1, [origin[0], origin[1], origin[2] + r])];
    let crystal = crystal(cube(l), &atoms);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    forces::run(&ctx, &cell, &gamma, method, settings, stencil).expect("forces")
}

/// What the molecular code says about H2 at one bond length.
struct Molecular {
    energy: f64,
    s_squared: f64,
    /// The force on atom 1 along the bond from the analytic gradient (dense
    /// integrals only; `NaN` for a fitted run).
    force: f64,
    /// `Ω_α + Ω_β` of the occupied orbitals, in Bohr².
    spread: f64,
}

/// `Σ_i ⟨i|r²|i⟩ − Σ_ij |⟨i|r|j⟩|²` over the first `occupied` columns of
/// `c`, times `weight`.
fn spread_of(
    mol: &Molecule,
    basis: &BasisSet,
    c: &Matrix<f64>,
    occupied: usize,
    weight: f64,
) -> f64 {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let n = basis.n_functions();
    let moment = |operator| {
        engine
            .one_electron(&ctx, mol, basis, operator, Derivative::Value)
            .expect("moment")
    };
    let element = |m: &Matrix<f64>, i: usize, j: usize| {
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                acc += c.get(mu, i) * m.get(mu, nu) * c.get(nu, j);
            }
        }
        acc
    };
    let mut spread = 0.0;
    for axis in Axis::ALL {
        let second = moment(OneElectronOperator::SecondMoment(axis, axis));
        let first = moment(OneElectronOperator::Dipole(axis));
        for i in 0..occupied {
            spread += weight * element(&second, i, i);
            for j in 0..occupied {
                spread -= weight * element(&first, i, j).powi(2);
            }
        }
    }
    spread
}

/// H2 at bond length `r` in STO-3G: unrestricted with stability following
/// when `broken`, so that a stretched bond breaks the spin symmetry, and
/// restricted otherwise.
fn molecular(r: f64, broken: bool, fock: FockBuild) -> Molecular {
    let ctx = Ctx::new();
    let atom = |z: f64| Atom {
        z: 1,
        position: Point::bohr(0.0, 0.0, z),
    };
    let mol = Molecule::new(vec![atom(0.0), atom(r)], 0, 1).expect("H2");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let mut settings = ScfSettings {
        convergence: 1e-11,
        fock,
        ..ScfSettings::default()
    };
    let analytic = fock == FockBuild::Dense;
    if broken {
        settings.stability = StabilitySettings {
            mode: StabilityMode::Follow,
            classes: Classes::real_only(),
            // The default step of 0.2 rad falls back to the restricted state
            // for H2 in a minimal basis; 0.4 leaves its basin.
            follow_step: 0.4,
            ..StabilitySettings::default()
        };
        let scf = qemicore_scf::uhf::run(&ctx, &mol, &basis, &engine, settings).expect("UHF");
        let force = if analytic {
            -qemicore_scf::grad::analytic::gradient_unrestricted(&ctx, &mol, &basis, &scf)
                .expect("gradient")[1][2]
        } else {
            f64::NAN
        };
        let spread = spread_of(
            &mol,
            &basis,
            &scf.alpha.coefficients,
            scf.alpha.n_occupied,
            1.0,
        ) + spread_of(
            &mol,
            &basis,
            &scf.beta.coefficients,
            scf.beta.n_occupied,
            1.0,
        );
        Molecular {
            energy: scf.energy_total,
            s_squared: scf.s_squared,
            force,
            spread,
        }
    } else {
        let scf = qemicore_scf::rhf::run(&ctx, &mol, &basis, &engine, settings).expect("RHF");
        let force = if analytic {
            -qemicore_scf::grad::analytic::gradient(&ctx, &mol, &basis, &scf).expect("gradient")[1]
                [2]
        } else {
            f64::NAN
        };
        // Two electrons per orbital: Ω_α + Ω_β is twice the spatial spread.
        let spread = spread_of(&mol, &basis, &scf.coefficients, scf.n_occupied, 2.0);
        Molecular {
            energy: scf.energy_total,
            s_squared: 0.0,
            force,
            spread,
        }
    }
}

/// `(F_analytic, F_fitted, dΩ/dR)` at bond length `r`: the analytic force,
/// the force of the molecular fitted energy and the derivative of the
/// spread, both by central differences of the molecular code.
fn molecular_force(r: f64, broken: bool) -> (f64, f64, f64) {
    let h = 1e-3;
    let exact = molecular(r, broken, FockBuild::Dense);
    let fitted = FockBuild::DensityFitted { auxiliary: JKFIT };
    let (plus, minus) = (
        molecular(r + h, broken, fitted),
        molecular(r - h, broken, fitted),
    );
    let (dense_plus, dense_minus) = (
        molecular(r + h, broken, FockBuild::Dense),
        molecular(r - h, broken, FockBuild::Dense),
    );
    if broken {
        // The same broken-symmetry state at every length.
        for m in [&exact, &plus, &minus, &dense_plus, &dense_minus] {
            assert!(m.s_squared > 0.5, "<S²> {}", m.s_squared);
        }
    }
    (
        exact.force,
        -(plus.energy - minus.energy) / (2.0 * h),
        (dense_plus.spread - dense_minus.spread) / (2.0 * h),
    )
}

/// The periodic force at two cell edges against the molecular one: within
/// the measured change between the cells, and after the fit and the image
/// law within what a faster-falling remainder leaves.
fn approaches_the_molecular_force(
    name: &str,
    r: f64,
    method: Method<'_>,
    broken: bool,
    bound: f64,
) {
    let (analytic, fitted, dspread) = molecular_force(r, broken);
    let edges = [12.0, 16.0];
    let stencil = two_point(2e-3);
    let mut remainders = Vec::new();
    let mut raw = Vec::new();
    for l in edges {
        let result = boxed(r, l, method, &settings(), stencil);
        let force = result.forces[1][2];
        let law = (2.0 * PI / 3.0) * dspread / l.powi(3);
        let remainder = force - fitted - law;
        println!(
            "{name}: L {l}: F {force:.10}  − analytic {:+.3e}  − fitted {:+.3e}  after the law \
             {remainder:+.3e}  (fit {:+.3e}, law {law:+.3e}); net {:.1e}",
            force - analytic,
            force - fitted,
            fitted - analytic,
            net(&result)
        );
        assert!(net(&result) < 1e-10);
        raw.push(force);
        remainders.push(remainder);
    }
    let measured = (raw[0] - raw[1]).abs();
    assert!(
        (raw[1] - analytic).abs() < measured,
        "{name}: {:e} against the box-size change {measured:e}",
        raw[1] - analytic
    );
    assert!(remainders[1].abs() < bound, "{name}: {:e}", remainders[1]);
    // The law takes out the L⁻³ part; what remains falls faster than L⁻³.
    let cubic = (edges[0] / edges[1]).powi(3);
    assert!(
        remainders[1].abs() < cubic * remainders[0].abs(),
        "{name}: {remainders:?}"
    );
}

/// Closed-shell H2 near its minimum.
#[test]
fn a_molecule_in_a_large_cell_has_the_analytic_molecular_force() {
    approaches_the_molecular_force("H2 RHF", 1.4, Method::Rhf, false, 2e-5);
}

/// H2 stretched to 3 Bohr, where the restricted state is unstable: the
/// periodic cycle from site moments `(+1, −1)` against the molecular UHF
/// that follows its instability, both broken-symmetry states with
/// `⟨S²⟩ = 0.774`.
#[test]
fn a_broken_symmetry_molecule_in_a_large_cell_has_the_molecular_uhf_force() {
    let method = Method::Uhf {
        spin: Spin::fixed(0),
        initial_moments: &[1.0, -1.0],
    };
    approaches_the_molecular_force("H2 BS-UHF", 3.0, method, true, 3e-5);
}

/// Richardson at `h = 5e-3` against a central difference at `h = 1e-3`,
/// whose own error is 25 times smaller than that of the central difference
/// at `5e-3`; and the free energy of a smeared state, whose forces on a
/// wide-gap molecule are those of the fixed occupations.
#[test]
fn richardson_extrapolation_and_smeared_states() {
    let tight = settings();
    let wide = boxed(1.4, 10.0, Method::Rhf, &tight, Stencil::default());
    let narrow = boxed(1.4, 10.0, Method::Rhf, &tight, two_point(1e-3));
    let estimate = wide.error_estimate.as_ref().expect("estimate");
    let (extrapolated, central, small) =
        (wide.forces[1][2], wide.central[1][2], narrow.forces[1][2]);
    println!(
        "Richardson {extrapolated:.10} (estimate {:.1e}), central at 5e-3 {central:.10}, at 1e-3 \
         {small:.10}",
        estimate[1][2]
    );
    assert_eq!(wide.evaluations, 1 + 12 * 2);
    assert!((central - small).abs() > 3e-6);
    assert!((extrapolated - small).abs() < 1e-6);
    // The estimate is that of the central difference, and it covers it.
    assert!((central - small).abs() < 1.2 * estimate[1][2]);
    assert!((central - extrapolated).abs() <= estimate[1][2] * (1.0 + 1e-12));

    let smeared = Settings {
        occupations: Occupations::FermiDirac { width: 0.01 },
        ..tight
    };
    let free = boxed(1.4, 10.0, Method::Rhf, &smeared, two_point(1e-3));
    assert_eq!(free.differentiated, Differentiated::FreeEnergy);
    assert!((free.forces[1][2] - small).abs() < 1e-9);
}

#[test]
fn malformed_requests_are_refused() {
    let ctx = Ctx::new();
    let crystal = crystal(cube(10.0), &[(1, [3.7, 4.1, 4.5]), (1, [3.7, 4.1, 5.9])]);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let gamma = KPoints::gamma(&ctx, &cell).expect("gamma");
    let code = |result: qemicore_common::Result<ForcesResult>| {
        let error = result.expect_err("a refusal");
        (error.code().to_string(), error.to_string())
    };
    for step in [0.0, f64::NAN, 1e-5, 0.2] {
        let (kind, _) = code(forces::run(
            &ctx,
            &cell,
            &gamma,
            Method::Rhf,
            &settings(),
            two_point(step),
        ));
        assert_eq!(kind, "INVALID_INPUT", "step {step}");
    }
    let (kind, message) = code(forces::run(
        &ctx,
        &cell,
        &gamma,
        Method::Rhf,
        &Settings::default(),
        Stencil::default(),
    ));
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("too loose"), "{message}");
    let (kind, _) = code(forces::run(
        &ctx,
        &cell,
        &gamma,
        Method::Uhf {
            spin: Spin::fixed(0),
            initial_moments: &[1.0],
        },
        &settings(),
        Stencil::default(),
    ));
    assert_eq!(kind, "INVALID_INPUT");

    // Thirty-three atoms: refused before any calculation.
    let many: Vec<(u32, [f64; 3])> = (0..33_u32)
        .map(|i| {
            let i = f64::from(i);
            (
                1,
                [
                    3.1 * (i % 4.0),
                    3.1 * ((i / 4.0).floor() % 4.0),
                    3.1 * (i / 16.0).floor(),
                ],
            )
        })
        .collect();
    let large = common::crystal(cube(12.4), &many);
    let crowded = Cell::open(&ctx, &large, 0, "STO-3G", JKFIT).expect("cell");
    let crowded_gamma = KPoints::gamma(&ctx, &crowded).expect("gamma");
    let (kind, message) = code(forces::run(
        &ctx,
        &crowded,
        &crowded_gamma,
        Method::Rhf,
        &settings(),
        Stencil::default(),
    ));
    assert_eq!(kind, "UNSUPPORTED");
    assert!(message.contains("33 atoms"), "{message}");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let (kind, _) = code(forces::run(
        &cancelled,
        &cell,
        &gamma,
        Method::Rhf,
        &settings(),
        Stencil::default(),
    ));
    assert_eq!(kind, "CANCELLED");
    let formal = fitting::formal_bytes(1, cell.auxiliary().n_functions(), 2).expect("bytes");
    let small = Ctx::new().with_memory_limit(formal / 2);
    let (kind, _) = code(forces::run(
        &small,
        &cell,
        &gamma,
        Method::Rhf,
        &settings(),
        Stencil::default(),
    ));
    assert_eq!(kind, "MEM_EXCEEDED");
}
