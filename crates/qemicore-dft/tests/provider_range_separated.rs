//! A range-separated hybrid through the molecular SCF drivers.
//!
//! `range_separated::run_molecular` hands the molecular drivers the
//! interaction and the contribution `range_separated::run` hands the
//! finite-basis one, so the two converge the same functional. Held here:
//! from the core guess the two are one iteration (same count, same energy);
//! from the atomic guess the energy agrees to the convergence threshold and
//! with the functional re-assembled apart from any driver; the weighted
//! exchange is used whole, checked against four-index sums over both
//! operators' integrals, and a contribution that would scale it again is
//! refused; and nothing differentiates the attenuated integrals.
//!
//! Small molecules, small bases and a coarse nonlocal grid, as in the
//! functional's own tests; the numbers printed are for those conditions.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe0;
use qemicore_dft::functional::wb97m_v::{MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, Wb97mV};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::range_separated::{
    self, Converged, Integrals, Job, MolecularOutcome, Outcome, Prepared, Reference,
};
use qemicore_ints::range_separated::{self as attenuated, Attenuation, Hybrid};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::finite_basis::{self, contributed};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::provider::{self, Consumer, Exchange, first_order};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;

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

/// Lithium hydride, off every axis.
fn lithium_hydride(charge: i32, multiplicity: u32) -> Molecule {
    molecule(
        &[("Li", [0.10, -0.20, 0.05]), ("H", [1.60, 1.45, 2.05])],
        charge,
        multiplicity,
    )
}

fn job<'a>(mol: &'a Molecule, basis: &'a BasisSet, reference: Reference) -> Job<'a> {
    Job {
        mol,
        basis,
        grid: GridSettings {
            radial: MINIMUM_RADIAL,
            angular_degree: MINIMUM_ANGULAR_DEGREE,
            prune: true,
        },
        nonlocal_grid: GridSettings {
            radial: 24,
            angular_degree: 11,
            prune: true,
        },
        integrals: Integrals::Dense,
        screening: Screening { threshold: 0.0 },
        reference,
        // Newton and stability off: what the finite-basis driver requires.
        scf: contributed::Settings::default().scf,
        guess: None,
    }
}

fn iterations(state: &Converged) -> u32 {
    match state {
        Converged::Restricted(r) => r.iterations,
        Converged::Unrestricted(r) => r.iterations,
    }
}

fn consistent(outcome: &Outcome) {
    assert!(
        (outcome.energy_total - outcome.evaluation.energy_total).abs() < 1e-9,
        "the driver's energy {} is not the functional assembled apart from it, {}",
        outcome.energy_total,
        outcome.evaluation.energy_total
    );
}

fn record(molecular: &MolecularOutcome) {
    let record = &molecular.provider;
    assert_eq!(record.exchange, Exchange::Weighted);
    assert!((record.exact_exchange - 1.0).abs() < f64::EPSILON);
    assert_eq!(record.contribution, Some("wB97M-V"));
    assert!(record.response && !record.native_kernel);
    assert!(
        record.identity.contains("omega = 0.3"),
        "{}",
        record.identity
    );
    assert!(
        record.identity.contains("0.15 K + (1 - 0.15)"),
        "{}",
        record.identity
    );
    assert!(
        record.identity.contains("dense integrals"),
        "{}",
        record.identity
    );
}

#[test]
fn the_molecular_driver_converges_the_functional_the_finite_basis_driver_does() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let work = job(&mol, &basis, Reference::Restricted);
    let prepared = Prepared::new(&ctx, Box::new(Wb97mV), &work).expect("prepared");
    let finite = prepared.solve(&ctx).expect("finite-basis");
    consistent(&finite);

    // From the core guess the molecular driver is the same iteration.
    let core = prepared
        .solve_molecular(&ctx, InitialGuess::Core)
        .expect("molecular, core guess");
    consistent(&core.outcome);
    record(&core);
    assert_eq!(
        iterations(&core.outcome.state),
        iterations(&finite.state),
        "one iteration, counted twice"
    );
    assert!(
        (core.outcome.energy_total - finite.energy_total).abs() < 1e-10,
        "{} vs {}",
        core.outcome.energy_total,
        finite.energy_total
    );

    // From the atomic guess it is another route to the same stationary
    // point of the same functional.
    let atomic = prepared
        .solve_molecular(&ctx, InitialGuess::Sad)
        .expect("molecular, atomic guess");
    consistent(&atomic.outcome);
    record(&atomic);
    let difference = atomic.outcome.energy_total - finite.energy_total;
    assert!(difference.abs() < 5e-8, "{difference:e}");
    assert_eq!(atomic.provider.second_order, SecondOrderMode::Off);
    assert_eq!(atomic.outcome.functional, "wB97M-V");
    assert!(atomic.outcome.nonlocal_points > 0);

    // What the finite-basis driver refuses beside a contribution, the
    // molecular one runs: Newton steps, their products from the provider.
    let mut newton = work;
    newton.scf.second_order = finite_basis::Settings::default().second_order;
    newton.scf.second_order.mode = SecondOrderMode::Always;
    let error = range_separated::run(&ctx, Box::new(Wb97mV), &newton).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT");
    let second_order =
        range_separated::run_molecular(&ctx, Box::new(Wb97mV), &newton, InitialGuess::Sad)
            .expect("molecular, Newton");
    consistent(&second_order.outcome);
    assert_eq!(second_order.provider.second_order, SecondOrderMode::Always);
    let newton_difference = second_order.outcome.energy_total - finite.energy_total;
    assert!(newton_difference.abs() < 5e-8, "{newton_difference:e}");
    println!(
        "wB97M-V LiH RKS/6-31G: E = {:.10} Eh; iterations: finite-basis driver (core guess) {}, \
         molecular driver from the core guess {}, from atomic densities {} ({difference:+.2e} \
         Eh), with Newton steps from the second iteration {} ({newton_difference:+.2e} Eh)",
        finite.energy_total,
        iterations(&finite.state),
        iterations(&core.outcome.state),
        iterations(&atomic.outcome.state),
        iterations(&second_order.outcome.state),
    );
}

/// An open shell, both spins through the paired build of the provider.
#[test]
fn an_open_shell_converges_the_functional_the_finite_basis_driver_does() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(1, 2);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let prepared = Prepared::new(
        &ctx,
        Box::new(Wb97mV),
        &job(&mol, &basis, Reference::Unrestricted),
    )
    .expect("prepared");
    let finite = prepared.solve(&ctx).expect("finite-basis");
    let atomic = prepared
        .solve_molecular(&ctx, InitialGuess::Sad)
        .expect("molecular, atomic guess");
    consistent(&atomic.outcome);
    record(&atomic);
    let difference = atomic.outcome.energy_total - finite.energy_total;
    println!(
        "wB97M-V LiH+ UKS/6-31G: E = {:.10} Eh; iterations: finite-basis driver (core guess) \
         {}, molecular driver from atomic densities {} ({difference:+.2e} Eh)",
        finite.energy_total,
        iterations(&finite.state),
        iterations(&atomic.outcome.state),
    );
    assert!(difference.abs() < 5e-8, "{difference:e}");
}

/// The weighted exchange is used whole — the energy is the one summed from
/// both operators' integrals with the weights applied once — and a
/// contribution that asks the driver to scale it again is refused.
#[test]
fn a_weighted_exchange_is_used_whole_and_never_scaled_again() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = lithium_hydride(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let n = basis.n_functions();
    let screening = Screening { threshold: 0.0 };
    let coulomb = Repulsion::Dense(
        engine
            .eri_dense(&ctx, &basis, screening, Derivative::Value)
            .expect("coulomb"),
    );
    let (omega, short, long) = (0.3, 0.15, 1.0);
    let long_range = Repulsion::Dense(
        attenuated::run(
            &ctx,
            &basis,
            Attenuation::long_range(omega).expect("omega"),
            screening,
        )
        .expect("long range"),
    );
    let hybrid = Hybrid::new(&coulomb, &long_range, short, long).expect("hybrid");
    let settings = first_order(ScfSettings::default());

    // Hartree–Fock on the weighted exchange: E = h + J − ½ K_eff.
    let run = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        range_separated::weighted(&hybrid, "test hybrid", 0),
        None,
    )
    .expect("scf");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron")
    };
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core");
    let (full, erf) = (
        coulomb.as_dense().expect("dense"),
        long_range.as_dense().expect("dense"),
    );
    let p = &run.scf.density;
    let energy_with = |exchange_scale: f64| {
        let mut energy = mol.nuclear_repulsion().expect("repulsion");
        for a in 0..n {
            for b in 0..n {
                energy += p.get(a, b) * h.get(a, b);
                for c in 0..n {
                    for d in 0..n {
                        let at = ((a * n + b) * n + c) * n + d;
                        let weighted = short * full[at] + (long - short) * erf[at];
                        energy += 0.5 * p.get(a, b) * p.get(c, d) * full[at]
                            - 0.25 * exchange_scale * p.get(a, c) * p.get(b, d) * weighted;
                    }
                }
            }
        }
        energy
    };
    let once = energy_with(1.0);
    println!(
        "LiH/STO-3G on c_SR K + (c_LR - c_SR) K_erf: driver {:.10} Eh, four-index sum {once:.10} Eh",
        run.scf.energy_total
    );
    assert!((run.scf.energy_total - once).abs() < 1e-10);
    // Scaled a second time by a hybrid's quarter it would be somewhere else.
    assert!((run.scf.energy_total - energy_with(0.25)).abs() > 1e-2);
    assert_eq!(run.provider.exchange, Exchange::Weighted);

    // A global hybrid's term beside the weighted provider: the mismatch.
    let pbe0 = XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe0), GridSettings::coarse())
        .expect("contribution");
    let error = provider::run_rhf(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        range_separated::weighted(&hybrid, "test hybrid", 0),
        Some(&pbe0),
    )
    .expect_err("double scaling");
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(text.contains("applied twice"), "{text}");
    assert!(text.contains("`test hybrid`"), "{text}");
}

#[test]
fn derivatives_frames_cancellation_and_memory_are_refused() {
    let ctx = Ctx::new();
    let mol = molecule(&[("Be", [0.0; 3])], 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let mut work = job(&mol, &basis, Reference::Restricted);
    // Asked for, accepted as a mode, and not run beside a contribution: the
    // state says nothing was analysed, not that it is stable.
    work.scf.stability.mode = StabilityMode::Check;
    let molecular =
        range_separated::run_molecular(&ctx, Box::new(Wb97mV), &work, InitialGuess::Sad)
            .expect("molecular");
    assert_eq!(molecular.provider.stability, StabilityMode::Check);
    let Converged::Restricted(converged) = &molecular.outcome.state else {
        panic!("a restricted job returned an unrestricted state");
    };
    assert!(converged.stability.is_none());
    for (consumer, words) in [
        (Consumer::Gradient, "an analytic nuclear gradient"),
        (Consumer::Hessian, "an analytic nuclear Hessian"),
        (
            Consumer::Polarizability,
            "an analytic polarizability response",
        ),
    ] {
        let error = molecular.provider.require(consumer).expect_err("refused");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains(words), "{text}");
        assert!(text.contains("range-separated exchange"), "{text}");
    }

    // Orbital frames are the finite-basis driver's.
    let framed = Job {
        guess: Some([&converged.coefficients, &converged.coefficients]),
        ..work
    };
    let error = range_separated::run_molecular(&ctx, Box::new(Wb97mV), &framed, InitialGuess::Sad)
        .expect_err("frames");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("named guess"), "{error}");

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error =
        range_separated::run_molecular(&cancelled, Box::new(Wb97mV), &work, InitialGuess::Sad)
            .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");

    let tight = Ctx::new().with_memory_limit(1 << 12);
    let error = range_separated::run_molecular(&tight, Box::new(Wb97mV), &work, InitialGuess::Sad)
        .expect_err("memory");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);
}

#[test]
fn the_molecular_range_separated_run_is_bitwise_identical_at_one_two_and_eight_threads() {
    // One closed-shell atom, solved unrestricted so that the paired build
    // runs: three converged runs have to stay affordable in a debug build.
    let mol = molecule(&[("Be", [0.0; 3])], 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let work = job(&mol, &basis, Reference::Unrestricted);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                range_separated::run_molecular(
                    &Ctx::new(),
                    Box::new(Wb97mV),
                    &work,
                    InitialGuess::Sad,
                )
                .expect("molecular")
            })
    };
    let reference = run(1);
    for threads in [2, 8] {
        let got = run(threads);
        assert_eq!(
            got.outcome.energy_total.to_bits(),
            reference.outcome.energy_total.to_bits(),
            "{threads} threads"
        );
        assert_eq!(
            iterations(&got.outcome.state),
            iterations(&reference.outcome.state)
        );
    }
}
