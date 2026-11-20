//! ωB97X-V, ωB97X-D4, B97M-V and B97M-D4 through the SCF drivers: against
//! PySCF, as variational methods, on a dispersion-bound dimer, and what each
//! route refuses.
//!
//! The point values are checked against libxc in `libxc_points.rs` and
//! against the papers in the crate's unit tests. What can only be seen here
//! is each functional assembled:
//!
//! * ωB97X-V and ωB97X-D4 through [`range_separated`], the driver ωB97M-V
//!   runs on, with and without the nonlocal term;
//! * B97M-V through [`NonlocalXcContribution`] beside the ordinary
//!   Hartree–Fock driver, which is how a functional with VV10 and no range
//!   separation runs;
//! * B97M-D4 through the ordinary [`XcContribution`], as SCAN runs, nuclear
//!   gradient included.
//!
//! The reference energies are PySCF 2.13.0's (libxc 7.0.0) on an unpruned
//! (200, 1454) grid with VV10 on an unpruned (75, 302) grid, generated once
//! (`b97_family_scf/README.md`); no test runs Python. The "D4" functionals
//! are compared without their D4 term, which is a function of the nuclear
//! positions added by the caller ([`d4`]); what is checked here of D4 is
//! that each functional's name finds its vendored damping row.
//!
//! Small molecules, small bases and a coarse nonlocal grid keep the file
//! affordable in a debug build; the agreement on finer grids, measured once
//! in an optimised build, is in the README beside the references.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::dispersion::d4;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b97m_v::{self, B97mD4, B97mV};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::wb97x_v::{Wb97xD4, Wb97xV};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::nonlocal_xc::NonlocalXcContribution;
use qemicore_dft::range_separated::{self, Integrals, Job, Prepared, Reference};
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
use qemicore_ints::{MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::finite_basis::{self, contributed};
use qemicore_scf::fock::{Contribution, Density, FockContribution};
use qemicore_scf::grad::analytic::{energy_weighted_density, energy_weighted_density_unrestricted};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;
use qemicore_tensor::dense::Matrix;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// Water, in Bohr: the geometry of the PySCF reference.
fn water(charge: i32) -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.221_103_6]),
            ("H", [0.0, 1.430_522_5, -0.882_525_7]),
            ("H", [0.0, -1.430_522_5, -0.882_525_7]),
        ],
        charge,
        if charge == 0 { 1 } else { 2 },
    )
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    // The stability analysis needs an exchange-correlation kernel, and these
    // functionals have none to give.
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// B97M-V's grid floor, which is also the grid ωB97X-V is run on here.
fn floor() -> GridSettings {
    GridSettings {
        radial: b97m_v::MINIMUM_RADIAL,
        angular_degree: b97m_v::MINIMUM_ANGULAR_DEGREE,
        prune: true,
    }
}

/// A nonlocal grid coarse enough for a debug build.
fn coarse_nonlocal() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: true,
    }
}

fn range_separated_job<'a>(mol: &'a Molecule, basis: &'a BasisSet) -> Job<'a> {
    let occupation = mol.occupation().expect("occupation");
    Job {
        mol,
        basis,
        grid: floor(),
        nonlocal_grid: coarse_nonlocal(),
        integrals: Integrals::Dense,
        screening: Screening { threshold: 0.0 },
        reference: if occupation.alpha == occupation.beta {
            Reference::Restricted
        } else {
            Reference::Unrestricted
        },
        scf: finite_basis::Settings {
            // Radicals converge slowly on this driver, which has no
            // exchange-correlation kernel for its Newton step: the water
            // cation takes about ninety iterations, above the default sixty.
            max_iterations: 200,
            ..contributed::Settings::default().scf
        },
        guess: None,
    }
}

/// A converged Kohn–Sham state on the ordinary driver: the total energy and
/// the two spin densities.
fn kohn_sham(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    term: &dyn FockContribution,
) -> (f64, Matrix<f64>, Matrix<f64>) {
    let engine = MdEngine::new();
    let occupation = mol.occupation().expect("occupation");
    if occupation.alpha == occupation.beta {
        let state = rhf::run_with(ctx, mol, basis, &engine, settings(), Some(term)).expect("rks");
        let half = state.density.axpy(-0.5, &state.density).expect("half");
        (state.energy_total, half.clone(), half)
    } else {
        let state = uhf::run_with(ctx, mol, basis, &engine, settings(), Some(term)).expect("uks");
        (
            state.energy_total,
            state.alpha.density.clone(),
            state.beta.density.clone(),
        )
    }
}

/// PySCF 2.13.0, libxc 7.0.0, 6-31G, unpruned (200, 1454) grid, `conv_tol`
/// `1e-12` (`b97_family_scf/README.md`). Hartree. Each functional without
/// VV10 (`nlc = False`), then with VV10 on an unpruned (75, 302) grid.
const PYSCF_WATER_HF: f64 = -75.984_077_023_966;
const PYSCF_WATER_WB97X: [f64; 2] = [-76.396_588_128_491, -76.353_910_152_242];
const PYSCF_WATER_B97M: [f64; 2] = [-76.402_302_621_223, -76.359_614_170_594];
const PYSCF_CATION_WB97X: [f64; 2] = [-75.937_228_755_202, -75.898_096_227_005];
const PYSCF_CATION_B97M: [f64; 2] = [-75.942_095_703_325, -75.902_956_990_373];

/// The four functionals on one molecule: `[ωB97X-D4, ωB97X-V, B97M-D4,
/// B97M-V]` total energies and the two VV10 energies, the D4 functionals
/// without their D4 term.
fn four(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> ([f64; 4], [f64; 2]) {
    let job = range_separated_job(mol, basis);
    // The molecular drivers, as a job runs them: an atomic-density start and
    // the Newton rescue. From the core Hamiltonian the plain iteration does
    // not converge the cation in sixty steps.
    let without = range_separated::run_molecular(ctx, Box::new(Wb97xD4), &job, InitialGuess::Sad)
        .expect("wB97X-D4")
        .outcome;
    assert_eq!(without.nonlocal_points, 0);
    assert_eq!(without.evaluation.nonlocal.to_bits(), 0.0_f64.to_bits());
    assert!(without.nonlocal_correlation.is_none());
    let with = range_separated::run_molecular(ctx, Box::new(Wb97xV), &job, InitialGuess::Sad)
        .expect("wB97X-V")
        .outcome;
    // The driver's energy is the one assembled independently of it.
    for outcome in [&without, &with] {
        assert!(
            (outcome.energy_total - outcome.evaluation.energy_total).abs() < 1e-9,
            "{}: {} vs {}",
            outcome.functional,
            outcome.energy_total,
            outcome.evaluation.energy_total
        );
    }

    let plain = XcContribution::new(ctx, mol, basis, Box::new(B97mD4), floor()).expect("B97M-D4");
    let (meta_without, _, _) = kohn_sham(ctx, mol, basis, &plain);
    let nonlocal =
        NonlocalXcContribution::new(ctx, mol, basis, Box::new(B97mV), floor(), coarse_nonlocal())
            .expect("B97M-V");
    let (meta_with, alpha, beta) = kohn_sham(ctx, mol, basis, &nonlocal);
    let parts = nonlocal
        .energies(
            ctx,
            &Density::Unrestricted {
                alpha: &alpha,
                beta: &beta,
            },
        )
        .expect("parts");
    (
        [
            without.energy_total,
            with.energy_total,
            meta_without,
            meta_with,
        ],
        [with.evaluation.nonlocal, parts.nonlocal],
    )
}

/// Self-consistent water/6-31G and its doublet cation are PySCF's, for all
/// four functionals.
///
/// The Hartree–Fock energy is compared first: it shows the two programs
/// hold the same basis and geometry, so what is left in the Kohn–Sham
/// differences is the functional, the exchange operators and the
/// quadratures. qemicore is on the (75, 29) grid — B97M-V's floor — against
/// PySCF's unpruned (200, 1454).
///
/// Without VV10 the two agree to the semilocal quadrature at the floor:
/// `2.3e-7` and `4.0e-7` Hartree for ωB97X (water, cation), `3.4e-6` and
/// `4.2e-6` for B97M, whose angular error at degree 29 is that size (its
/// method card; PySCF's own (75, 302) grid stands `3.1e-6` from its
/// (200, 1454)). With VV10, the nonlocal grid here is (24, 11), far coarser
/// than any production grid so that a debug build affords it, and it is
/// what limits the agreement: the VV10 energy on it stands `1.9e-5` Hartree
/// from the (75, 29) nonlocal grid's. The tolerance with VV10 is that
/// grid's error and not the functional's. On (200, 53) with a (75, 29)
/// nonlocal grid, measured once in an optimised build, all eight energies
/// are within `2.3e-7` of PySCF's (README).
#[test]
fn self_consistent_water_and_its_cation_are_pyscfs() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    for (charge, wb97x, b97m) in [
        (0, PYSCF_WATER_WB97X, PYSCF_WATER_B97M),
        (1, PYSCF_CATION_WB97X, PYSCF_CATION_B97M),
    ] {
        let mol = water(charge);
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        if charge == 0 {
            let hf = rhf::run(&ctx, &mol, &basis, &engine, settings()).expect("rhf");
            println!(
                "HF: qemicore {:.10}, PySCF {PYSCF_WATER_HF:.10}",
                hf.energy_total
            );
            assert!((hf.energy_total - PYSCF_WATER_HF).abs() < 1e-7);
        }
        let (energies, vv10) = four(&ctx, &mol, &basis);
        let references = [wb97x[0], wb97x[1], b97m[0], b97m[1]];
        let labels = ["wB97X-D4 (no D4)", "wB97X-V", "B97M-D4 (no D4)", "B97M-V"];
        for (index, label) in labels.iter().enumerate() {
            let difference = energies[index] - references[index];
            println!(
                "charge {charge}, {label}: qemicore {:.10}, PySCF {:.10}, difference {difference:+.2e}",
                energies[index], references[index]
            );
            let tolerance = [1e-6, 3e-5, 6e-6, 3e-5][index];
            assert!(difference.abs() < tolerance, "{label}: {difference:e}");
        }
        // The VV10 energy itself against PySCF's, as the difference of its
        // two self-consistent totals (which includes the relaxation of the
        // density, second order in the term).
        for (pair, (ours, reference)) in [(vv10[0], wb97x), (vv10[1], b97m)].iter().enumerate() {
            let theirs = reference[1] - reference[0];
            println!(
                "charge {charge}, VV10 of functional {pair}: {ours:.8} here, {theirs:.8} as PySCF's \
                 difference of totals"
            );
            assert!((ours - theirs).abs() < 4e-5, "{ours} vs {theirs}");
        }
    }
}

fn pseudo_random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix<f64> {
    let mut state = seed;
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let value = scale * (((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            acc += a.get(i, j) * b.get(i, j);
        }
    }
    acc
}

/// Lithium hydride, off every axis.
fn lithium_hydride(positions: [[f64; 3]; 2], charge: i32) -> Molecule {
    molecule(
        &[("Li", positions[0]), ("H", positions[1])],
        charge,
        if charge == 0 { 1 } else { 2 },
    )
}

const RELAXED: [[f64; 3]; 2] = [[0.10, -0.20, 0.05], [1.60, 1.45, 2.05]];

/// The Kohn–Sham matrix each route hands the driver is the derivative of
/// the energy it reports, with the nonlocal term present.
///
/// ωB97X-V: the whole energy of [`Prepared::evaluate`] — semilocal GGA, both
/// exchange operators, VV10 — along random symmetric directions at the
/// converged restricted density. B97M-V: the contribution's own energy
/// (semilocal meta-GGA plus VV10), restricted along random directions and
/// unrestricted along orbital rotations, because the functional reads `τ`
/// and a random step drives a one-electron channel through zero in the tail
/// (see `wb97m_v_scf.rs`).
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "three probes that share the molecule, the basis and the converged density"
)]
fn the_fock_matrix_is_the_derivative_of_the_energy_with_the_nonlocal_term() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(RELAXED, 0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let n = basis.n_functions();
    let h = 2e-6;

    let prepared = Prepared::new(&ctx, Box::new(Wb97xV), &range_separated_job(&mol, &basis))
        .expect("prepared");
    let outcome = prepared.solve(&ctx).expect("scf");
    let range_separated::Converged::Restricted(state) = &outcome.state else {
        panic!("a restricted solve returns a restricted state");
    };
    let density = &state.density;
    let value = prepared
        .evaluate(&ctx, &Density::Restricted(density))
        .expect("evaluate");
    let Contribution::Restricted(fock) = &value.fock else {
        panic!("a restricted density must give one matrix");
    };
    for trial in 0..2 {
        let direction = pseudo_random_symmetric(n, 17 + trial, 1.0);
        let energy_at = |sign: f64| {
            let displaced = density.axpy(sign * h, &direction).unwrap();
            prepared
                .evaluate(&ctx, &Density::Restricted(&displaced))
                .expect("evaluate")
                .energy_total
        };
        let numeric = (energy_at(1.0) - energy_at(-1.0)) / (2.0 * h);
        let analytic = trace(fock, &direction);
        println!("wB97X-V, direction {trial}: Tr FΔ = {analytic:.9e}, difference {numeric:.9e}");
        assert!(
            (numeric - analytic).abs() < 2e-6 * analytic.abs().max(1.0),
            "{analytic} vs {numeric}"
        );
    }

    // B97M-V, restricted: the term's energy and potential at the same
    // density.
    let term = NonlocalXcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(B97mV),
        floor(),
        coarse_nonlocal(),
    )
    .expect("B97M-V");
    let evaluated = term
        .evaluate(&ctx, &Density::Restricted(density))
        .expect("evaluate");
    let Some(Contribution::Restricted(potential)) = &evaluated.fock else {
        panic!("a restricted density must give one matrix");
    };
    for trial in 0..2 {
        let direction = pseudo_random_symmetric(n, 29 + trial, 1.0);
        let energy_at = |sign: f64| {
            let displaced = density.axpy(sign * h, &direction).unwrap();
            term.evaluate(&ctx, &Density::Restricted(&displaced))
                .expect("evaluate")
                .energy
        };
        let numeric = (energy_at(1.0) - energy_at(-1.0)) / (2.0 * h);
        let analytic = trace(potential, &direction);
        println!("B97M-V, direction {trial}: Tr VΔ = {analytic:.9e}, difference {numeric:.9e}");
        assert!(
            (numeric - analytic).abs() < 2e-6 * analytic.abs().max(1.0),
            "{analytic} vs {numeric}"
        );
    }

    // B97M-V, unrestricted, at the converged doublet cation. The beta
    // channel holds one core electron, so the directions are orbital
    // rotations, which keep each spin density a density: one spin's occupied
    // orbital `i` is turned into a virtual `a` by an angle `θ`, and the
    // energy is differenced in `θ` about `θ = 0.2`.
    let cation = lithium_hydride(RELAXED, 1);
    let term = NonlocalXcContribution::new(
        &ctx,
        &cation,
        &basis,
        Box::new(B97mV),
        floor(),
        coarse_nonlocal(),
    )
    .expect("B97M-V");
    let engine = MdEngine::new();
    let state =
        uhf::run_with(&ctx, &cation, &basis, &engine, settings(), Some(&term)).expect("uks");
    let channels = [&state.alpha, &state.beta];
    for (spin, (i, a)) in [
        (0_usize, (1_usize, 2_usize)),
        (0, (0, 4)),
        (1, (0, 1)),
        (1, (0, 3)),
    ] {
        let rotated = |theta: f64| {
            let c = &channels[spin].coefficients;
            let (sin, cos) = theta.sin_cos();
            let (mut density, mut slope) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
            for mu in 0..n {
                for nu in 0..n {
                    let mut value = 0.0;
                    for k in 0..channels[spin].n_occupied {
                        if k != i {
                            value += c.get(mu, k) * c.get(nu, k);
                        }
                    }
                    let occupied = |x: usize| cos * c.get(x, i) + sin * c.get(x, a);
                    let virtual_ = |x: usize| cos * c.get(x, a) - sin * c.get(x, i);
                    density.set(mu, nu, value + occupied(mu) * occupied(nu));
                    slope.set(
                        mu,
                        nu,
                        occupied(mu) * virtual_(nu) + virtual_(mu) * occupied(nu),
                    );
                }
            }
            (density, slope)
        };
        let evaluate_at = |theta: f64| {
            let (density, slope) = rotated(theta);
            let (alpha, beta) = if spin == 0 {
                (&density, &state.beta.density)
            } else {
                (&state.alpha.density, &density)
            };
            let value = term
                .evaluate(&ctx, &Density::Unrestricted { alpha, beta })
                .expect("evaluate");
            let Some(Contribution::Unrestricted {
                alpha: v_alpha,
                beta: v_beta,
            }) = &value.fock
            else {
                panic!("an unrestricted density must give two matrices");
            };
            (
                value.energy,
                trace(if spin == 0 { v_alpha } else { v_beta }, &slope),
            )
        };
        let (theta, step) = (0.2, 1e-4);
        let (_, analytic) = evaluate_at(theta);
        let numeric = (evaluate_at(theta + step).0 - evaluate_at(theta - step).0) / (2.0 * step);
        println!(
            "B97M-V, spin {spin}, rotation {i} → {a}: dE/dθ = {analytic:.9e}, difference \
             {numeric:.9e}"
        );
        assert!(
            analytic.abs() > 1e-3,
            "the probe must be away from stationarity"
        );
        assert!(
            (numeric - analytic).abs() < 1e-6 * analytic.abs().max(1.0),
            "{analytic} vs {numeric}"
        );
    }
}

/// Lithium and hydrogen `2.19` Bohr apart — compressed, so the forces are
/// large — and off every axis, so no component vanishes by symmetry.
const COMPRESSED: [[f64; 3]; 2] = [[0.10, -0.20, 0.05], [1.00, 0.85, 1.75]];

fn displaced(direction: [[f64; 3]; 2], step: f64) -> [[f64; 3]; 2] {
    std::array::from_fn(|atom| {
        std::array::from_fn(|axis| COMPRESSED[atom][axis] + step * direction[atom][axis])
    })
}

/// B97M-D4's SCF energy (without D4) of lithium hydride or its cation at
/// the grid floor.
fn b97m_energy(positions: [[f64; 3]; 2], charge: i32) -> f64 {
    let ctx = Ctx::new();
    let mol = lithium_hydride(positions, charge);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(B97mD4), floor()).expect("xc");
    kohn_sham(&ctx, &mol, &basis, &xc).0
}

/// B97M-D4 is an ordinary meta-GGA, so it has what SCAN has: the nuclear
/// gradient assembled from the converged density — the `τ` term, the moving
/// grid and the Becke-weight response included — is the derivative of its
/// SCF energy, restricted and unrestricted. (The D4 term's own gradient is
/// `dispersion_d4.rs`'s subject.) B97M-V has no such gradient: VV10 has none
/// here, and the integrator refuses the semilocal part's alone.
#[test]
fn the_nuclear_gradient_of_b97m_d4_is_the_derivative_of_its_scf_energy() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let direction = [[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6]];
    for charge in [0, 1] {
        let mol = lithium_hydride(COMPRESSED, charge);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(B97mD4), floor()).expect("xc");
        let (alpha, beta, weighted) = if charge == 0 {
            let state =
                rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc)).expect("rks");
            let half = state.density.axpy(-0.5, &state.density).expect("half");
            let weighted = energy_weighted_density(&state);
            (half.clone(), half, weighted)
        } else {
            let state =
                uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&xc)).expect("uks");
            let weighted = energy_weighted_density_unrestricted(&state);
            (
                state.alpha.density.clone(),
                state.beta.density.clone(),
                weighted,
            )
        };
        let total = alpha.axpy(1.0, &beta).expect("total");
        let kinetic =
            one_electron(&ctx, &mol, &basis, OneElectron::Kinetic, &total).expect("kinetic");
        let nuclear = one_electron(&ctx, &mol, &basis, OneElectron::NuclearAttraction, &total)
            .expect("nuclear");
        let overlap =
            one_electron(&ctx, &mol, &basis, OneElectron::Overlap, &weighted).expect("overlap");
        let coulomb = two_electron_scaled(&ctx, &basis, &alpha, &beta, 0.0).expect("coulomb");
        let repulsion = mol.nuclear_repulsion_gradient().expect("repulsion");
        let exchange_correlation = xc
            .gradient(&ctx, &basis, &alpha, &beta)
            .expect("xc gradient");
        let projected: f64 = (0..mol.len())
            .map(|atom| {
                (0..3)
                    .map(|axis| {
                        (kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                            + coulomb[atom][axis]
                            + repulsion[atom][axis]
                            + exchange_correlation[atom][axis])
                            * direction[atom][axis]
                    })
                    .sum::<f64>()
            })
            .sum();
        let step = 5e-4;
        let numerical = (b97m_energy(displaced(direction, step), charge)
            - b97m_energy(displaced(direction, -step), charge))
            / (2.0 * step);
        println!(
            "charge {charge}: g·d analytic {projected:.9e}, central difference {numerical:.9e}"
        );
        assert!(
            (projected - numerical).abs() < 2e-6 * numerical.abs().max(1e-2),
            "{projected} vs {numerical}"
        );
    }
    // The functional with VV10 has no gradient to offer.
    let mol = lithium_hydride(COMPRESSED, 0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let error = XcContribution::new(&ctx, &mol, &basis, Box::new(B97mV), floor())
        .expect_err("B97M-V is not an ordinary contribution");
    assert_eq!(error.code(), "UNSUPPORTED");
}

const KCAL_PER_HARTREE: f64 = 627.509_474;

fn helium(positions: &[f64]) -> Molecule {
    Molecule::new(
        positions
            .iter()
            .map(|&z| Atom::new("He", Point::angstrom(0.0, 0.0, z)).expect("He"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// The grids of `wb97m_v_dimer.rs`: finer than the floor, because the
/// helium dimer's well is 0.02 kcal/mol.
fn dimer_grids() -> (GridSettings, GridSettings) {
    (
        GridSettings {
            radial: 99,
            angular_degree: 29,
            prune: true,
        },
        GridSettings {
            radial: 40,
            angular_degree: 17,
            prune: true,
        },
    )
}

/// Total energy and VV10 energy of helium atoms at the given positions.
type Energies = fn(&Ctx, &[f64]) -> (f64, f64);

/// Total energy and VV10 energy of helium atoms with ωB97X-V.
fn helium_wb97x_v(ctx: &Ctx, positions: &[f64]) -> (f64, f64) {
    let mol = helium(positions);
    let basis = BasisSet::build("aug-cc-pVDZ", &mol).expect("basis");
    let (grid, nonlocal_grid) = dimer_grids();
    let job = Job {
        grid,
        nonlocal_grid,
        ..range_separated_job(&mol, &basis)
    };
    let outcome = range_separated::run(ctx, Box::new(Wb97xV), &job).expect("scf");
    (outcome.energy_total, outcome.evaluation.nonlocal)
}

/// Total energy and VV10 energy of helium atoms with B97M-V.
fn helium_b97m_v(ctx: &Ctx, positions: &[f64]) -> (f64, f64) {
    let mol = helium(positions);
    let basis = BasisSet::build("aug-cc-pVDZ", &mol).expect("basis");
    let (grid, nonlocal_grid) = dimer_grids();
    let term = NonlocalXcContribution::new(ctx, &mol, &basis, Box::new(B97mV), grid, nonlocal_grid)
        .expect("B97M-V");
    let (energy, alpha, beta) = kohn_sham(ctx, &mol, &basis, &term);
    let parts = term
        .energies(
            ctx,
            &Density::Unrestricted {
                alpha: &alpha,
                beta: &beta,
            },
        )
        .expect("parts");
    (energy, parts.nonlocal)
}

/// The helium dimer is bound by both functionals, and inside the minimum it
/// is the nonlocal term that binds it: at 2.8 Å the rest of each functional
/// is repulsive where the whole is attractive.
///
/// Three geometries per functional, to stay affordable; the six-point curves
/// measured once in an optimised build are in the README. Not counterpoise
/// corrected, aug-cc-pVDZ: the well depths are those of this basis (ωB97X-V
/// `0.023` kcal/mol at 2.8–3.0 Å, B97M-V `0.033` at 3.0 Å, against an
/// accepted `0.022` at 2.97 Å — recalled, not read).
#[test]
fn the_helium_dimer_is_bound_by_the_nonlocal_term() {
    let ctx = Ctx::new();
    let functionals: [(&str, Energies); 2] =
        [("wB97X-V", helium_wb97x_v), ("B97M-V", helium_b97m_v)];
    for (label, energies) in functionals {
        let (atom, atom_nonlocal) = energies(&ctx, &[0.0]);
        let mut curve = Vec::new();
        for separation in [2.4, 2.8, 3.2] {
            let (dimer, dimer_nonlocal) = energies(&ctx, &[0.0, separation]);
            let total = (dimer - 2.0 * atom) * KCAL_PER_HARTREE;
            let nonlocal = (dimer_nonlocal - 2.0 * atom_nonlocal) * KCAL_PER_HARTREE;
            println!(
                "{label}, {separation:.1} Å: {total:+.4} kcal/mol, VV10 {nonlocal:+.4}, without \
                 {:+.4}",
                total - nonlocal
            );
            curve.push((total, nonlocal));
        }
        // The wall, the well and the tail.
        assert!(curve[0].0 > 0.05, "{label}: the wall at 2.4 Å is repulsive");
        assert!(
            curve[1].0 < -0.01 && curve[1].0 > -0.06,
            "{label}: bound at 2.8 Å by {}",
            curve[1].0
        );
        assert!(
            curve[2].0 < -0.01 && curve[2].0 > -0.06,
            "{label}: bound at 3.2 Å by {}",
            curve[2].0
        );
        // Without VV10 the dimer is not bound at 2.8 Å.
        assert!(
            curve[1].0 - curve[1].1 > 0.0,
            "{label}: without VV10 {}",
            curve[1].0 - curve[1].1
        );
        // The nonlocal contribution is attractive everywhere and decays.
        assert!(
            curve
                .windows(2)
                .all(|pair| pair[0].1 < pair[1].1 && pair[1].1 < 0.0),
            "{label}: {curve:?}"
        );
    }
}

/// Each route takes the functionals it completes and refuses the others by
/// name, and each D4 functional's name finds its vendored damping row.
#[test]
fn each_route_refuses_what_it_would_run_incompletely() {
    let ctx = Ctx::new();
    let mol = water(0);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");

    // The ordinary contribution: B97M-D4 only.
    for (functional, name) in [
        (Box::new(Wb97xV) as Box<dyn Functional>, "wB97X-V"),
        (Box::new(Wb97xD4), "wB97X-D4"),
        (Box::new(B97mV), "B97M-V"),
    ] {
        let error = XcContribution::new(&ctx, &mol, &basis, functional, floor())
            .expect_err("more than a semilocal part");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains(name), "{error}");
    }
    assert!(XcContribution::new(&ctx, &mol, &basis, Box::new(B97mD4), floor()).is_ok());

    // The nonlocal contribution: B97M-V only.
    for (functional, name, hint) in [
        (
            Box::new(Wb97xV) as Box<dyn Functional>,
            "wB97X-V",
            "range_separated",
        ),
        (Box::new(Wb97xD4), "wB97X-D4", "range_separated"),
        (Box::new(B97mD4), "B97M-D4", "no nonlocal correlation"),
        (Box::new(Pbe), "PBE", "no nonlocal correlation"),
    ] {
        let error =
            NonlocalXcContribution::new(&ctx, &mol, &basis, functional, floor(), coarse_nonlocal())
                .expect_err("not a functional with VV10 and no range separation");
        assert_eq!(error.code(), "UNSUPPORTED");
        let message = error.to_string();
        assert!(
            message.contains(name) && message.contains(hint),
            "{message}"
        );
    }
    let term = NonlocalXcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(B97mV),
        floor(),
        coarse_nonlocal(),
    )
    .expect("B97M-V");
    assert_eq!(term.name(), "B97M-V");
    assert_eq!(term.exact_exchange().to_bits(), 0.0_f64.to_bits());
    assert!(term.density_kernel().is_none() && term.warmup().is_none());
    let declared = term.nonlocal_correlation();
    assert_eq!((declared.b, declared.c), (6.0, 0.01));
    assert!(term.points() > term.nonlocal_points() && term.nonlocal_points() > 0);
    assert!(term.workspace_bytes() > 0);

    // The range-separated driver: ωB97X-V and ωB97X-D4, not the B97M pair.
    for functional in [Box::new(B97mV) as Box<dyn Functional>, Box::new(B97mD4)] {
        let error = Prepared::new(&ctx, functional, &range_separated_job(&mol, &basis))
            .expect_err("no range separation");
        assert_eq!(error.code(), "UNSUPPORTED");
    }

    // B97M-V's semilocal part has a grid floor, enforced on both routes.
    let below = GridSettings {
        radial: b97m_v::MINIMUM_RADIAL - 1,
        angular_degree: b97m_v::MINIMUM_ANGULAR_DEGREE,
        prune: true,
    };
    let error = XcContribution::new(&ctx, &mol, &basis, Box::new(B97mD4), below)
        .expect_err("below the floor");
    assert_eq!(error.code(), "UNSUPPORTED");
    let error = NonlocalXcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(B97mV),
        below,
        coarse_nonlocal(),
    )
    .expect_err("below the floor");
    assert_eq!(error.code(), "UNSUPPORTED");

    // D4: the functionals without VV10 find their rows by their own names;
    // the ones with it are refused, because VV10 is their dispersion.
    let row = d4::parameters_for_functional(Wb97xD4.name()).expect("wB97X-D4 row");
    assert_eq!((row.s8, row.a1, row.a2), (0.5093, 0.0662, 5.4487));
    let row = d4::parameters_for_functional(B97mD4.name()).expect("B97M-D4 row");
    assert_eq!((row.s8, row.a1, row.a2), (0.6633, 0.4288, 3.9935));
    for name in [Wb97xV.name(), B97mV.name()] {
        let error = d4::parameters_for_functional(name).expect_err("carries VV10");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("VV10"), "{error}");
    }
}
