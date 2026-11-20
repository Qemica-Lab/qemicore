//! The factorised multireference stack with factors that are exact to
//! rounding — Cholesky vectors at `1e-12` — against the dense
//! implementations: CASSCF, the orbital gradient away from convergence,
//! and every NEVPT2 and CASPT2 number.
//!
//! The dense code is the independent reference: it transforms the `nbf⁴`
//! array where the code under test contracts three-index factors, and the
//! two share no integral assembly.

mod factorized_support;
mod mr_factorized_support;

use std::time::Instant;

use mr_factorized_support::{
    System, closed, largest_difference, lithium_hydride, nitrogen, theories, tight, water,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, factorized};
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::mrpt::{self, caspt2, factorized as pt, nevpt2};

/// The threshold at which Cholesky vectors reproduce the integrals to
/// rounding.
const EXACT: f64 = 1e-12;

/// Agreement required of every energy, in Hartree.
const TOLERANCE: f64 = 1e-9;

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual:.13} against {expected:.13}, difference {:.3e}",
        actual - expected
    );
}

/// CASSCF and the perturbation theories both ways on one case; returns the
/// largest energy difference seen.
fn agree(
    ctx: &Ctx,
    system: &System,
    name: &str,
    space: &ActiveSpace,
    sector: Sector,
    settings: casscf::Settings,
) -> f64 {
    let clock = Instant::now();
    let frozen = settings.frozen_core;
    let cholesky = system.mol.cholesky(ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    let dense = system.casscf(ctx, space, sector, settings);
    let reference = system.factorised(factors, &system.mol.coefficients);
    let fact = factorized::run(ctx, &reference, space, sector, settings).expect("factorised");
    let mut worst = (fact.energy_total - dense.energy_total).abs();
    close(fact.energy_total, dense.energy_total, TOLERANCE, name);
    close(fact.energy_core, dense.energy_core, 1e-8, name);
    assert!(fact.gradient_norm <= settings.gradient_tolerance);
    assert!(dense.gradient_norm <= settings.gradient_tolerance);
    let occupations = largest_difference(&fact.natural_occupations, &dense.natural_occupations);
    assert!(occupations < 1e-7, "{name}: occupations {occupations:e}");
    close(fact.spin_squared, dense.spin_squared, 1e-8, name);
    println!(
        "{name}: CASSCF {:.10} Eh, difference {:.1e}, occupations {occupations:.1e}, \
         iterations {} (factorised) and {} (dense), {} vectors",
        fact.energy_total,
        fact.energy_total - dense.energy_total,
        fact.iterations,
        dense.iterations,
        cholesky.rank
    );
    // The same algorithm on numbers that differ in their last bits takes
    // the same path, give or take the iteration at which a gradient norm of
    // the size of the tolerance crosses it.
    assert!(fact.iterations.abs_diff(dense.iterations) <= 1, "{name}");

    let theories = theories(frozen);
    let old = mrpt::run(ctx, &dense, &theories).expect("dense theories");
    let new = pt::run(
        ctx,
        &fact,
        &pt::Reference::from_casscf(&fact, &reference),
        &theories,
    )
    .expect("factorised theories");
    assert_eq!(old.entries.len(), new.baseline.entries.len());
    for (a, b) in new.baseline.entries.iter().zip(&old.entries) {
        assert_eq!(a.method, b.method);
        close(a.energy_total, b.energy_total, TOLERANCE, &a.method);
        close(a.correction, b.correction, TOLERANCE, &a.method);
        worst = worst.max((a.correction - b.correction).abs());
        println!(
            "  {:<12} correction {:.10} Eh, difference {:.1e}",
            a.method,
            a.correction,
            a.correction - b.correction
        );
    }
    let (sc_new, sc_old) = (
        &new.baseline
            .nevpt2
            .as_ref()
            .expect("nevpt2")
            .strongly_contracted,
        &old.nevpt2.as_ref().expect("nevpt2").strongly_contracted,
    );
    for (a, b) in sc_new.classes.iter().zip(&sc_old.classes) {
        close(*a, *b, TOLERANCE, "an SC-NEVPT2 class");
    }
    let (c_new, c_old) = (
        new.baseline.caspt2.as_ref().expect("caspt2"),
        old.caspt2.as_ref().expect("caspt2"),
    );
    for (a, b) in c_new.classes.iter().zip(&c_old.classes) {
        close(*a, *b, TOLERANCE, "a CASPT2 class");
    }
    close(
        c_new.first_order_norm,
        c_old.first_order_norm,
        1e-8,
        "the CASPT2 first-order norm",
    );
    println!("  {name}: {:.1} s", clock.elapsed().as_secs_f64());
    worst
}

#[test]
fn water_in_a_split_valence_basis_singlet_and_triplet() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let singlet = agree(
        &ctx,
        &system,
        "H2O/6-31G CAS(4,4)",
        &system.window(4, 4),
        closed(4),
        tight(),
    );
    // The triplet converges linearly at a slower rate; the two runs take
    // the same path whatever the tolerance, so a looser one compares them
    // as well.
    let triplet = agree(
        &ctx,
        &system,
        "H2O/6-31G CAS(4,4) triplet",
        &system.window(4, 4),
        Sector { alpha: 3, beta: 1 },
        casscf::Settings {
            gradient_tolerance: 1e-5,
            ..casscf::Settings::default()
        },
    );
    println!("largest difference: {:.1e} Eh", singlet.max(triplet));
}

#[test]
fn lithium_hydride_and_water_in_a_polarised_basis_with_a_frozen_core() {
    let ctx = Ctx::new();
    let lih = System::new(&ctx, &lithium_hydride(), "STO-3G");
    agree(
        &ctx,
        &lih,
        "LiH/STO-3G CAS(2,2)",
        &lih.window(2, 2),
        closed(2),
        tight(),
    );
    let system = System::new(&ctx, &water(), "cc-pVDZ");
    agree(
        &ctx,
        &system,
        "H2O/cc-pVDZ CAS(4,4) frozen 1s",
        &system.window(4, 4),
        closed(4),
        casscf::Settings {
            frozen_core: 1,
            ..tight()
        },
    );
}

/// Away from convergence the two gradients are the same vector, element by
/// element: the generalised Fock matrix they are differences of is built
/// from the factors here and from the transformed array there.
#[test]
fn the_orbital_gradient_at_the_scf_orbitals_is_the_dense_one_element_by_element() {
    let ctx = Ctx::new();
    for (system, electrons, orbitals, sector, frozen) in [
        (System::new(&ctx, &water(), "6-31G"), 6, 6, closed(6), 0),
        (
            System::new(&ctx, &water(), "6-31G"),
            4,
            4,
            Sector { alpha: 3, beta: 1 },
            1,
        ),
        (
            System::new(&ctx, &nitrogen(2.4), "STO-3G"),
            6,
            6,
            closed(6),
            0,
        ),
    ] {
        let space = system.window(electrons, orbitals);
        let cholesky = system.mol.cholesky(&ctx, EXACT);
        let factors = Factors::from_cholesky(&cholesky, EXACT);
        let dense = casscf::orbital_gradient(
            &ctx,
            &system.dense(&system.mol.coefficients),
            &space,
            sector,
            frozen,
        )
        .expect("dense gradient");
        let fact = factorized::orbital_gradient(
            &ctx,
            &system.factorised(factors, &system.mol.coefficients),
            &space,
            sector,
            frozen,
        )
        .expect("factorised gradient");
        assert_eq!(fact.rotations, dense.rotations);
        let norm = dense.values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let worst = largest_difference(&fact.values, &dense.values);
        println!(
            "{} rotations, largest gradient element {norm:.3e}, largest difference {worst:.1e}",
            dense.rotations.len()
        );
        // A gradient that is zero would make this comparison empty.
        assert!(norm > 1e-3, "the orbitals are already stationary: {norm:e}");
        assert!(worst < 1e-10, "{worst:e}");
        close(fact.energy, dense.energy, 1e-10, "the CASCI energy");
    }
}

/// The active integrals of a factorised result have their eight images bit
/// for bit, which is why the result carries no symmetrisation record.
#[test]
fn the_active_integrals_are_symmetric_by_construction() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let cholesky = system.mol.cholesky(&ctx, 1e-6);
    let factors = Factors::from_cholesky(&cholesky, 1e-6);
    let space = system.window(4, 4);
    let result = factorized::run(
        &ctx,
        &system.factorised(factors, &system.mol.coefficients),
        &space,
        closed(4),
        casscf::Settings::default(),
    )
    .expect("factorised");
    let m = 4;
    let g = &result.active_hamiltonian.two_body;
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * m + q) * m + r) * m + s].to_bits();
    for p in 0..m {
        for q in 0..m {
            assert_eq!(
                result.active_hamiltonian.one_body.get(p, q).to_bits(),
                result.active_hamiltonian.one_body.get(q, p).to_bits()
            );
            for r in 0..m {
                for s in 0..m {
                    let value = at(p, q, r, s);
                    for image in [
                        at(q, p, r, s),
                        at(p, q, s, r),
                        at(q, p, s, r),
                        at(r, s, p, q),
                        at(s, r, p, q),
                        at(r, s, q, p),
                        at(s, r, q, p),
                    ] {
                        assert_eq!(value, image);
                    }
                }
            }
        }
    }
}

/// Orbitals that are not optimised, a partition that is not a window — the
/// core and active columns interleaved — and a constant in the Hamiltonian:
/// the perturbation theories from factors against the dense ones on the
/// transformed integrals, with the uncontracted energy as well.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one reference taken through both theories and every contraction, both ways"
)]
fn an_interleaved_partition_in_scf_orbitals_with_a_constant() {
    const CONSTANT: f64 = 1.5;
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let c = &system.mol.coefficients;
    let space = ActiveSpace {
        core: vec![0, 1, 3],
        active: vec![2, 4, 5, 6],
        electrons: 4,
    };
    let sector = closed(4);
    let hamiltonian = ActiveHamiltonian {
        one_body: ao2mo::one_electron(&system.mol.core, c).expect("one-electron transform"),
        two_body: ao2mo::full(&ctx, &system.mol.eri, c).expect("two-electron transform"),
        core_energy: CONSTANT,
    };
    let dense = mrpt::Reference {
        hamiltonian: &hamiltonian,
        space: &space,
        sector,
    };
    let cholesky = system.mol.cholesky(&ctx, EXACT);
    let own = pt::Reference {
        core_hamiltonian: &system.mol.core,
        overlap: &system.mol.overlap,
        coefficients: c,
        factors: Factors::from_cholesky(&cholesky, EXACT),
        correlation: None,
        space: &space,
        sector,
        constant: CONSTANT,
    };
    let settings = nevpt2::Settings {
        frozen_core: 1,
        partially_contracted: true,
        uncontracted: true,
        ..nevpt2::Settings::default()
    };
    let old = nevpt2::run(&ctx, &dense, &settings).expect("dense nevpt2");
    let new = pt::evaluate_nevpt2(&ctx, &own, &settings)
        .expect("nevpt2")
        .nevpt2;
    close(
        new.reference_energy,
        old.reference_energy,
        TOLERANCE,
        "reference",
    );
    for (name, a, b) in [
        (
            "strongly contracted",
            Some(&new.strongly_contracted),
            Some(&old.strongly_contracted),
        ),
        (
            "partially contracted",
            new.partially_contracted.as_ref(),
            old.partially_contracted.as_ref(),
        ),
        (
            "uncontracted",
            new.uncontracted.as_ref(),
            old.uncontracted.as_ref(),
        ),
    ] {
        let (a, b) = (a.expect("requested"), b.expect("requested"));
        println!(
            "{name}: {:.10} Eh, difference {:.1e}",
            a.correction,
            a.correction - b.correction
        );
        close(a.correction, b.correction, TOLERANCE, name);
        close(a.total, b.total, TOLERANCE, name);
        close(a.first_order_norm, b.first_order_norm, 1e-8, name);
    }
    assert_eq!(new.perturbers, old.perturbers);
    // The constant is in the energies once.
    let without = pt::evaluate_nevpt2(
        &ctx,
        &pt::Reference {
            constant: 0.0,
            ..own
        },
        &settings,
    )
    .expect("nevpt2")
    .nevpt2;
    close(
        new.reference_energy - without.reference_energy,
        CONSTANT,
        1e-12,
        "the constant",
    );
    close(
        new.strongly_contracted.correction,
        without.strongly_contracted.correction,
        1e-12,
        "the correction with and without the constant",
    );

    let settings = caspt2::Settings {
        frozen_core: 1,
        shift: caspt2::Shift::Imaginary(0.2),
        tolerance: 1e-11,
        ..caspt2::Settings::default()
    };
    let old = caspt2::run(&ctx, &dense, &settings).expect("dense caspt2");
    let new = pt::evaluate_caspt2(&ctx, &own, &settings)
        .expect("caspt2")
        .report
        .result;
    println!(
        "CASPT2 with an imaginary shift: {:.10} Eh, difference {:.1e}",
        new.correction,
        new.correction - old.correction
    );
    close(new.correction, old.correction, TOLERANCE, "CASPT2");
    close(new.total, old.total, TOLERANCE, "CASPT2 total");
    assert_eq!(new.retained, old.retained);

    // The IPEA shift and a regulariser of the diagonal denominators reach
    // the factorised evaluation through the same functions.
    for regulariser in [
        caspt2::Regulariser::None,
        caspt2::Regulariser::SigmaTwo(1.0),
    ] {
        let settings = caspt2::Settings {
            frozen_core: 1,
            ipea: 0.25,
            regulariser,
            tolerance: 1e-11,
            ..caspt2::Settings::default()
        };
        let old = caspt2::run(&ctx, &dense, &settings).expect("dense caspt2");
        let new = pt::evaluate_caspt2(&ctx, &own, &settings)
            .expect("caspt2")
            .report
            .result;
        println!(
            "CASPT2 with IPEA 0.25 and {regulariser:?}: {:.10} Eh, difference {:.1e}",
            new.correction,
            new.correction - old.correction
        );
        close(new.correction, old.correction, TOLERANCE, "CASPT2 options");
        assert_eq!(new.ipea_shift.to_bits(), 0.25_f64.to_bits());
        assert_eq!(new.regulariser, regulariser);
        assert_eq!(
            new.shifted_correction.is_some(),
            regulariser != caspt2::Regulariser::None
        );
        if let (Some(a), Some(b)) = (new.shifted_correction, old.shifted_correction) {
            close(a, b, TOLERANCE, "CASPT2 options before correction");
        }
        assert_eq!(new.retained, old.retained);
    }
}

/// **State averaging.** The factorised state-averaged CASSCF with exact
/// factors is the dense one — the average, every state, the occupations,
/// the relaxed check — and `run_states` from the factors is the dense
/// `run_states`, state by state and line by line; each entry point refuses
/// the other's input.
#[test]
fn a_state_average_from_exact_factors_is_the_dense_one() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "6-31G");
    let space = system.window(4, 4);
    let sector = closed(4);
    let settings = casscf::Settings {
        max_iterations: 200,
        ..tight()
    };
    let average = casscf::StateAverage::new(&[2.0, 1.0]).expect("weights");
    let cholesky = system.mol.cholesky(&ctx, EXACT);
    let factors = Factors::from_cholesky(&cholesky, EXACT);
    let dense = casscf::run_state_averaged(
        &ctx,
        &system.dense(&system.mol.coefficients),
        &space,
        sector,
        &average,
        settings,
    )
    .expect("dense average");
    let reference = system.factorised(factors, &system.mol.coefficients);
    let fact = factorized::run_state_averaged(&ctx, &reference, &space, sector, &average, settings)
        .expect("factorised average");
    close(fact.energy_total, dense.energy_total, TOLERANCE, "average");
    close(
        fact.energy_active,
        dense.energy_active,
        1e-8,
        "active energy",
    );
    let (a, b) = (
        fact.state_average.as_ref().expect("factorised states"),
        dense.state_average.as_ref().expect("dense states"),
    );
    assert_eq!(a.len(), 2);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.weight.to_bits(), y.weight.to_bits());
        close(x.energy_total, y.energy_total, 1e-8, "state");
        close(x.spin_squared, y.spin_squared, 1e-8, "state spin");
    }
    let occupations = largest_difference(&fact.natural_occupations, &dense.natural_occupations);
    assert!(occupations < 1e-6, "occupations {occupations:e}");
    let (rf, rd) = (
        fact.relaxed.expect("factorised check"),
        dense.relaxed.expect("dense check"),
    );
    assert!(rf.lowest_curvature > -casscf::RELAXED_NEGATIVE_CURVATURE);
    close(
        rf.lowest_curvature,
        rd.lowest_curvature,
        1e-4,
        "relaxed curvature",
    );
    assert!(
        fact.budget
            .omitted
            .iter()
            .any(|o| o.starts_with("state averaging"))
    );

    let theories = theories(0);
    let old = mrpt::run_states(&ctx, &dense, &theories).expect("dense states");
    let own = pt::Reference::from_casscf(&fact, &reference);
    let new = pt::run_states(&ctx, &fact, &own, &theories).expect("factorised states");
    assert_eq!(old.len(), new.len());
    for (k, (o, n)) in old.iter().zip(&new).enumerate() {
        assert_eq!(o.entries.len(), n.baseline.entries.len());
        for (x, y) in n.baseline.entries.iter().zip(&o.entries) {
            assert_eq!(x.method, y.method);
            close(
                x.energy_total,
                y.energy_total,
                1e-8,
                &format!("state {k} {}", x.method),
            );
            close(
                x.correction,
                y.correction,
                TOLERANCE,
                &format!("state {k} {}", x.method),
            );
        }
    }
    assert_eq!(
        pt::run(&ctx, &fact, &own, &theories).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let single = factorized::run(&ctx, &reference, &space, sector, tight()).expect("single");
    assert!(single.state_average.is_none() && single.relaxed.is_none());
    assert_eq!(
        pt::run_states(
            &ctx,
            &single,
            &pt::Reference::from_casscf(&single, &reference),
            &theories
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
}
