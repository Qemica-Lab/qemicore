//! Vertical excitations in a continuum: the nonequilibrium responses of
//! `nonequilibrium` driving the excited-state solvers of
//! `qemicore_dft::tddft::solvent`.
//!
//! What is asserted is what must hold in any basis: the vacuum limit to the
//! bit, linearity, symmetry and sign of the response kernels, agreement of
//! the two routes to the ptSS correction, a triplet kernel that is exactly
//! zero, the equilibrium/nonequilibrium orderings, and the sign of the
//! formaldehyde n→π* shift in water. Magnitudes are printed and compared
//! with the literature in the messages only, never asserted to a tolerance
//! tighter than "plausible": the bases are tiny.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::solvent::{self, Continuum, Kernel, Problem, Solvated};
use qemicore_dft::tddft::{self, Excitations, Molecular, Spin, dense, tda};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution, FockResponse};
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_scf::stability::StabilityMode;
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::nonequilibrium::{self, Polarisation, WATER_OPTICAL_DIELECTRIC};
use qemicore_solv::smd::WATER_DIELECTRIC;
use qemicore_solv::sum::Sum;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::angstrom(*x, *y, *z)).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap()
}

/// Formaldehyde, C2v, in Ångström (the TDDFT tests' geometry).
fn formaldehyde() -> Molecule {
    molecule(&[
        ("C", [0.0, 0.0, 0.0]),
        ("O", [0.0, 0.0, 1.208]),
        ("H", [0.0, 0.943, -0.587]),
        ("H", [0.0, -0.943, -0.587]),
    ])
}

fn water() -> Molecule {
    molecule(&[
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.757, 0.587]),
        ("H", [0.0, -0.757, 0.587]),
    ])
}

fn scf_settings() -> ScfSettings {
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    settings
}

fn continuum_settings(static_epsilon: f64, optical_epsilon: f64) -> nonequilibrium::Settings {
    nonequilibrium::Settings {
        static_epsilon,
        optical_epsilon,
        screening: Screening::Cpcm,
        cavity: CavitySettings::default(),
    }
}

fn water_solvent() -> nonequilibrium::Settings {
    continuum_settings(
        WATER_DIELECTRIC,
        nonequilibrium::optical_dielectric("water").unwrap(),
    )
}

fn request(roots: usize, spin: Spin, kernel: Kernel) -> solvent::Settings {
    solvent::Settings {
        excitations: tddft::Settings {
            roots,
            spin,
            tolerance: 1e-8,
            ..tddft::Settings::default()
        },
        problem: Problem::TammDancoff,
        kernel,
    }
}

type Factory = fn() -> Box<dyn Functional>;

fn b3lyp() -> Box<dyn Functional> {
    Box::new(B3lyp)
}

/// A converged SCF, in vacuum when `ground` is `None`.
fn scf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<&XcContribution>,
    ground: Option<&dyn FockContribution>,
) -> RhfResult {
    let engine = MdEngine::new();
    let sum;
    let contribution: Option<&dyn FockContribution> = match (xc, ground) {
        (Some(xc), Some(ground)) => {
            sum = Sum::new(vec![xc, ground]).unwrap();
            Some(&sum)
        }
        (Some(xc), None) => Some(xc),
        (None, ground) => ground,
    };
    rhf::run_with(ctx, mol, basis, &engine, scf_settings(), contribution).unwrap()
}

/// Gas-phase TDA states and the solvated ones, side by side.
struct Pair {
    gas_energy: f64,
    solvated_energy: f64,
    gas: Excitations,
    solvated: Solvated,
}

fn pair(
    mol: &Molecule,
    basis: &str,
    functional: Option<Factory>,
    solvent_settings: nonequilibrium::Settings,
    request: solvent::Settings,
) -> Pair {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build(basis, mol).unwrap();
    let xc = functional
        .map(|f| XcContribution::new(&ctx, mol, &basis, f(), GridSettings::coarse()).unwrap());

    let gas_scf = scf(&ctx, mol, &basis, xc.as_ref(), None);
    let gas_molecular = Molecular::new(
        &ctx,
        mol,
        &basis,
        &engine,
        scf_settings(),
        &gas_scf,
        xc.as_ref(),
    )
    .unwrap();
    let gas_interaction = gas_molecular.interaction(&ctx).unwrap();
    let gas_reference = gas_molecular
        .reference(&ctx, &gas_scf, &gas_interaction)
        .unwrap();
    let gas = tda::run(&ctx, &gas_reference, request.excitations).unwrap();

    let continuum = nonequilibrium::run(&ctx, mol, &basis, &engine, solvent_settings).unwrap();
    let ground = cpcm::run(&ctx, mol, &basis, &engine, solvent_settings.ground_state()).unwrap();
    let solvated_scf = scf(&ctx, mol, &basis, xc.as_ref(), Some(&ground));
    let molecular = Molecular::new(
        &ctx,
        mol,
        &basis,
        &engine,
        scf_settings(),
        &solvated_scf,
        xc.as_ref(),
    )
    .unwrap()
    .with_environment(&ctx, &ground)
    .unwrap();
    let interaction = molecular.interaction(&ctx).unwrap();
    let reference = molecular
        .reference(&ctx, &solvated_scf, &interaction)
        .unwrap();
    let (optical, statics) = (continuum.optical(), continuum.statics());
    let solvated = solvent::run(
        &ctx,
        &reference,
        Continuum {
            optical: &optical,
            statics: &statics,
        },
        request,
    )
    .unwrap();
    Pair {
        gas_energy: gas_scf.energy_total,
        solvated_energy: solvated_scf.energy_total,
        gas,
        solvated,
    }
}

fn ev(hartree: f64) -> f64 {
    hartree / HARTREE_PER_EV
}

fn print(label: &str, pair: &Pair) {
    let lr = pair.solvated.linear_response.as_ref();
    for (index, (gas, state)) in pair
        .gas
        .states
        .iter()
        .zip(&pair.solvated.states)
        .enumerate()
    {
        let lr_energy = state.linear_response.map_or(f64::NAN, |m| m.energy);
        println!(
            "{label} state {}: gas {:.4} eV (f {:.4}) | zeroth-order {:.4} | LR({}) {:.4} | \
             ptSS absorption {:.4} | equilibrium {:.4} | emission {:.4} | lambda {:.4} eV | \
             Q_inf {:.4} Q_s {:.4} eV | shift(ptSS) {:+.4} shift(LR) {:+.4} eV | overlap {:.3}",
            index + 1,
            ev(gas.energy),
            gas.oscillator_strength,
            ev(state.zeroth_order),
            pair.solvated.kernel.name(),
            ev(lr_energy),
            ev(state.absorption),
            ev(state.equilibrium),
            ev(state.emission),
            ev(state.reorganisation),
            ev(state.optical),
            ev(state.statics),
            ev(state.absorption - gas.energy),
            ev(lr_energy - gas.energy),
            state.linear_response.map_or(f64::NAN, |m| m.overlap),
        );
    }
    if let Some(lr) = lr {
        assert!(lr.warnings.is_empty(), "{:?}", lr.warnings);
    }
}

/// `ε_s = ε∞ = 1`: the continuum is switched off by its scale factor, so the
/// solvated route must reproduce the gas phase bit for bit — SCF energy,
/// zeroth-order and LR excitation energies, and every ptSS quantity.
#[test]
fn the_vacuum_limit_is_the_gas_phase_to_the_bit() {
    let vacuum = continuum_settings(1.0, 1.0);
    for (label, functional) in [("CIS", None), ("B3LYP TDA", Some(b3lyp as Factory))] {
        let pair = pair(
            &formaldehyde(),
            "sto-3g",
            functional,
            vacuum,
            request(3, Spin::Singlet, Kernel::Nonequilibrium),
        );
        assert_eq!(
            pair.gas_energy.to_bits(),
            pair.solvated_energy.to_bits(),
            "{label}"
        );
        let lr = pair.solvated.linear_response.as_ref().unwrap();
        for ((gas, zeroth), (state, linear)) in pair
            .gas
            .states
            .iter()
            .zip(&pair.solvated.zeroth_order.states)
            .zip(pair.solvated.states.iter().zip(&lr.states))
        {
            for value in [
                zeroth.energy,
                linear.energy,
                state.absorption,
                state.equilibrium,
                state.emission,
            ] {
                assert_eq!(value.to_bits(), gas.energy.to_bits(), "{label}");
            }
            assert_eq!(state.optical.to_bits(), 0.0_f64.to_bits());
            assert_eq!(state.statics.to_bits(), 0.0_f64.to_bits());
            assert_eq!(gas.x, linear.x, "{label}");
        }
    }
}

fn symmetric(n: usize, seed: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let value = 0.15 + 0.11 * ((i * 7 + j * 3 + seed * 5) % 13) as f64 - 0.4;
            m.set(i, j, value);
            m.set(j, i, value);
        }
    }
    m
}

/// The response kernels are linear, symmetric (`Tr[D₁ F(D₂)] = Tr[D₂ F(D₁)]`)
/// and negative semidefinite, the optical one is the static one scaled by
/// `f(ε∞)/f(ε_s)`, the static response's Fock term is C-PCM's to the bit,
/// and the two routes to `½ ΔV·q(ΔV)` — the surface quadratic form and the
/// trace of the AO response — agree.
#[test]
fn the_response_kernels_are_linear_symmetric_and_stabilising() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = formaldehyde();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let n = basis.n_functions();
    let settings = water_solvent();
    let continuum = nonequilibrium::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let (optical, statics) = (continuum.optical(), continuum.statics());
    let zero = Matrix::zeros(n, n);
    let response = |r: &dyn FockResponse, d: &Matrix<f64>| {
        r.response(&ctx, [&zero, &zero], [d, &zero])
            .unwrap()
            .alpha()
            .clone()
    };
    let (d1, d2) = (symmetric(n, 1), symmetric(n, 2));
    for kernel in [&optical as &dyn FockResponse, &statics] {
        let (r1, r2) = (response(kernel, &d1), response(kernel, &d2));
        let (a, b) = (trace_product(&d1, &r2), trace_product(&d2, &r1));
        assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} {b}");
        let sum = response(kernel, &d1.axpy(1.0, &d2).unwrap());
        let parts = r1.axpy(1.0, &r2).unwrap();
        assert!(sum.axpy(-1.0, &parts).unwrap().max_abs() <= 1e-12 * parts.max_abs());
        assert!(trace_product(&d1, &r1) < 0.0 && trace_product(&d2, &r2) < 0.0);
        assert!(r1.is_symmetric(1e-14 * r1.max_abs()));
        // The direction split between spins does not matter, only the total.
        let half = Matrix::zeros(n, n).axpy(0.5, &d1).unwrap();
        let split = kernel
            .response(&ctx, [&zero, &zero], [&half, &half])
            .unwrap();
        assert!(split.alpha().axpy(-1.0, &r1).unwrap().max_abs() <= 1e-13 * r1.max_abs());
        assert_eq!(
            response(kernel, &zero).max_abs().to_bits(),
            0.0_f64.to_bits()
        );
    }
    let scale = |epsilon: f64| Screening::Cpcm.factor(epsilon).unwrap();
    let ratio =
        trace_product(&d1, &response(&optical, &d1)) / trace_product(&d1, &response(&statics, &d1));
    let expected = scale(WATER_OPTICAL_DIELECTRIC) / scale(WATER_DIELECTRIC);
    assert!((ratio - expected).abs() < 1e-12, "{ratio} {expected}");

    let ground = cpcm::run(&ctx, &mol, &basis, &engine, settings.ground_state()).unwrap();
    let a = ground.evaluate(&ctx, &Density::Restricted(&d1)).unwrap();
    let b = statics.evaluate(&ctx, &Density::Restricted(&d1)).unwrap();
    assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    let (fa, fb) = (a.fock.unwrap(), b.fock.unwrap());
    assert_eq!(fa.alpha().as_slice(), fb.alpha().as_slice());

    for which in [Polarisation::Optical, Polarisation::Static] {
        let kernel: &dyn FockResponse = match which {
            Polarisation::Optical => &optical,
            Polarisation::Static => &statics,
        };
        let surface = continuum.quadratic(&ctx, which, &d1).unwrap();
        let trace = 0.5 * trace_product(&d1, &response(kernel, &d1));
        assert!(
            (surface - trace).abs() <= 1e-12 * surface.abs(),
            "{surface} {trace}"
        );
        assert!(surface < 0.0);
    }
}

/// The dense singlet `A + B` with the optical kernel is symmetric and lies
/// below the kernel-free one by a negative semidefinite matrix; the triplet
/// with a kernel is the triplet without one, exactly.
#[test]
fn the_kernel_is_negative_semidefinite_and_absent_for_triplets() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = formaldehyde();
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = water_solvent();
    let continuum = nonequilibrium::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let ground = cpcm::run(&ctx, &mol, &basis, &engine, settings.ground_state()).unwrap();
    let solvated_scf = scf(&ctx, &mol, &basis, None, Some(&ground));
    let molecular = Molecular::new(
        &ctx,
        &mol,
        &basis,
        &engine,
        scf_settings(),
        &solvated_scf,
        None,
    )
    .unwrap()
    .with_environment(&ctx, &ground)
    .unwrap();
    let interaction = molecular.interaction(&ctx).unwrap();
    let bare = molecular
        .reference(&ctx, &solvated_scf, &interaction)
        .unwrap();
    let optical = continuum.optical();
    let with = bare.clone().with_environment(Some(&optical));

    let plain = dense::matrices(&ctx, &bare, Spin::Singlet).unwrap();
    let kernel = dense::matrices(&ctx, &with, Spin::Singlet).unwrap();
    assert!(kernel.asymmetry < 1e-12, "{}", kernel.asymmetry);
    assert_eq!(plain.minus.as_slice(), kernel.minus.as_slice());
    let difference = kernel.plus.axpy(-1.0, &plain.plus).unwrap();
    let (values, _) = linalg::eigh(&ctx, &difference).unwrap();
    let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    println!("optical kernel in A+B: eigenvalues {lowest:.3e} .. {highest:.3e} Eh");
    assert!(highest <= 1e-12 && lowest < -1e-6);

    let triplet_plain = dense::matrices(&ctx, &bare, Spin::Triplet).unwrap();
    let triplet_kernel = dense::matrices(&ctx, &with, Spin::Triplet).unwrap();
    assert_eq!(
        triplet_plain.plus.as_slice(),
        triplet_kernel.plus.as_slice()
    );

    // The same through the solver: triplet LR states are the zeroth-order ones.
    let statics = continuum.statics();
    let triplets = solvent::run(
        &ctx,
        &bare,
        Continuum {
            optical: &optical,
            statics: &statics,
        },
        request(2, Spin::Triplet, Kernel::Nonequilibrium),
    )
    .unwrap();
    let lr = triplets.linear_response.as_ref().unwrap();
    for (a, b) in triplets.zeroth_order.states.iter().zip(&lr.states) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    }
    // ptSS terms do apply to a triplet: it moves charge too.
    assert!(triplets.states[0].optical < 0.0);
    // The unrelaxed difference density conserves charge and moves one
    // electron for a TDA state.
    let change = solvent::difference_density(&bare, &triplets.zeroth_order.states[0]).unwrap();
    assert!(trace_product(&change, molecular.overlap()).abs() < 1e-12);
    assert!((triplets.states[0].moved_electrons - 1.0).abs() < 1e-12);

    // A reference that already carries an environment is refused.
    let refused = solvent::run(
        &ctx,
        &with,
        Continuum {
            optical: &optical,
            statics: &statics,
        },
        request(1, Spin::Singlet, Kernel::None),
    )
    .unwrap_err();
    assert_eq!(refused.code(), "INVALID_INPUT");
}

/// Equilibrium ≤ nonequilibrium for both prescriptions, emission below the
/// relaxed state, and λ ≥ 0, state by state.
fn orderings(label: &str, neq: &Solvated, eq: &Solvated) {
    let tolerance = 1e-10;
    let neq_lr = neq.linear_response.as_ref().unwrap();
    let eq_lr = eq.linear_response.as_ref().unwrap();
    for (index, state) in neq.states.iter().enumerate() {
        assert!(
            state.optical <= 0.0 && state.statics <= state.optical,
            "{label}"
        );
        assert!(state.equilibrium <= state.absorption + tolerance, "{label}");
        assert!(
            state.absorption <= state.zeroth_order + tolerance,
            "{label}"
        );
        assert!(state.emission <= state.equilibrium + tolerance, "{label}");
        assert!(state.reorganisation >= 0.0, "{label}");
        let stokes = state.absorption - state.emission;
        assert!(
            (stokes - 2.0 * state.reorganisation).abs() < 1e-12,
            "{label}"
        );
        let (a, b) = (neq_lr.states[index].energy, eq_lr.states[index].energy);
        assert!(
            b <= a + tolerance && a <= state.zeroth_order + tolerance,
            "{label}"
        );
    }
}

/// Formaldehyde's dark n→π* state blue-shifts in water because the ground
/// state is more polar than the excited state. The experimental shift is
/// about +0.21 eV (Kongsted et al. 2004, as quoted by Lischner and Arias,
/// arXiv:1104.3175, who also note that continuum models underestimate it).
/// Asserted: a positive ptSS shift below 0.5 eV, a LR kernel term at most a
/// quarter of the ptSS one for this dark state, and the orderings.
#[test]
fn formaldehyde_n_pi_star_blue_shifts_in_water() {
    for (label, functional) in [
        ("H2CO/6-31G CIS", None),
        ("H2CO/6-31G B3LYP TDA", Some(b3lyp as Factory)),
    ] {
        let neq = pair(
            &formaldehyde(),
            "6-31g",
            functional,
            water_solvent(),
            request(2, Spin::Singlet, Kernel::Nonequilibrium),
        );
        let eq = pair(
            &formaldehyde(),
            "6-31g",
            functional,
            water_solvent(),
            request(2, Spin::Singlet, Kernel::Equilibrium),
        );
        print(label, &neq);
        orderings(label, &neq.solvated, &eq.solvated);
        let (gas, state) = (&neq.gas.states[0], &neq.solvated.states[0]);
        assert!(
            gas.oscillator_strength < 1e-3,
            "{label}: S1 is not the dark n->pi*"
        );
        let shift = ev(state.absorption - gas.energy);
        assert!(shift > 0.0 && shift < 0.5, "{label}: ptSS shift {shift} eV");
        let lr = state.linear_response.unwrap();
        assert!(lr.overlap > 0.9, "{label}");
        let lr_term = (lr.energy - state.zeroth_order).abs();
        // The transition density of a dark state has no monopole or dipole
        // but higher multipoles: small, not zero (CIS/6-31G: 0.010 eV
        // against a ptSS term of 0.080 eV).
        assert!(
            lr_term < 0.25 * state.optical.abs(),
            "{label}: LR term {lr_term}"
        );
        assert!(
            neq.solvated.warnings.is_empty(),
            "{:?}",
            neq.solvated.warnings
        );
    }
}

/// Water's lowest singlet is bright: its LR term is a visible red shift of
/// the zeroth-order energy, and its ptSS shift is a blue shift, as the
/// experimental gas-to-liquid shift of the first absorption band is.
#[test]
fn water_bright_state_has_a_visible_linear_response_term() {
    let label = "H2O/6-31G CIS";
    let neq = pair(
        &water(),
        "6-31g",
        None,
        water_solvent(),
        request(2, Spin::Singlet, Kernel::Nonequilibrium),
    );
    let eq = pair(
        &water(),
        "6-31g",
        None,
        water_solvent(),
        request(2, Spin::Singlet, Kernel::Equilibrium),
    );
    print(label, &neq);
    orderings(label, &neq.solvated, &eq.solvated);
    let (gas, state) = (&neq.gas.states[0], &neq.solvated.states[0]);
    assert!(gas.oscillator_strength > 1e-2, "{label}");
    let lr = state.linear_response.unwrap();
    assert!(lr.energy < state.zeroth_order - 1e-5, "{label}");
    assert!(ev(state.absorption - gas.energy) > 0.0, "{label}");
    // The budget carries the residual and the LR/ptSS spread.
    assert_eq!(state.budget.terms.len(), 2);
}

/// The full (Casida) problem: the de-excitation amplitudes enter the
/// difference density, so more than one electron is moved, and the
/// orderings hold as in the Tamm–Dancoff case.
#[test]
fn the_full_problem_counts_de_excitations() {
    let label = "H2CO/STO-3G B3LYP TDDFT";
    let full = |kernel| solvent::Settings {
        problem: Problem::Full,
        ..request(2, Spin::Singlet, kernel)
    };
    let neq = pair(
        &formaldehyde(),
        "sto-3g",
        Some(b3lyp as Factory),
        water_solvent(),
        full(Kernel::Nonequilibrium),
    );
    let eq = pair(
        &formaldehyde(),
        "sto-3g",
        Some(b3lyp as Factory),
        water_solvent(),
        full(Kernel::Equilibrium),
    );
    print(label, &neq);
    assert_eq!(neq.solvated.zeroth_order.method.name(), "TDDFT");
    orderings(label, &neq.solvated, &eq.solvated);
    for state in &neq.solvated.states {
        assert!(state.moved_electrons > 1.0, "{label}");
    }
}
