//! CASPT2 above the 32 orbitals a determinant word holds.
//!
//! The determinant frame cannot run there, so nothing in this file above
//! that size is compared with it directly. What stands in for it:
//!
//! - **A limit that is a theorem.** With no active orbital CASPT2 is MP2,
//!   compared with `mp2::run` at 41 orbitals.
//! - **Exact additivity with an independent reference for each part.** A
//!   molecule with an active space beside a closed-shell atom it does not
//!   interact with: the energy of the pair, 37 orbitals, must be the
//!   molecule's energy — from the *frame*, at 7 orbitals — plus the atom's
//!   MP2 energy from `mp2::run`, class by class. CASPT2 is not additive in
//!   general, but it is beside a closed shell.
//! - **Properties of the theory.** The energy does not depend on the
//!   orbitals chosen within the core and the external space, and it is the
//!   same bits on one, two and eight threads.
//! - **The known defect, with its size.** CASPT2 is not size-consistent
//!   between two systems that both have active orbitals. The deviation is
//!   measured in a basis the frame reaches, by both evaluations, and again
//!   above 32 orbitals, where it must have the same sign and stay of the
//!   same small order.

mod cc_support;
mod mrpt_support;

use std::sync::OnceLock;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_corr::mrpt::caspt2::{self, Caspt2Result, Evaluation, Report, Shift};
use qemicore_corr::mrpt::{self, Class, Reference};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };

fn water_atoms() -> [(&'static str, [f64; 3]); 3] {
    [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ]
}

/// A converged molecule with its integrals over the SCF orbitals, computed
/// once for the tests that share it.
struct System {
    mol: Molecular,
    h: ActiveHamiltonian,
}

/// Water in aug-cc-pVDZ: 41 orbitals, beyond the frame.
fn augmented() -> &'static System {
    static SYSTEM: OnceLock<System> = OnceLock::new();
    SYSTEM.get_or_init(|| {
        let ctx = Ctx::new();
        let mol = molecular(&ctx, &molecule(&water_atoms(), 0), "aug-cc-pVDZ");
        let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
        System { mol, h }
    })
}

fn window(core: usize, active: usize, sector: Sector) -> ActiveSpace {
    ActiveSpace {
        core: (0..core).collect(),
        active: (core..core + active).collect(),
        electrons: sector.alpha + sector.beta,
    }
}

fn settings(evaluation: Evaluation, frozen: usize, shift: Shift) -> caspt2::Settings {
    caspt2::Settings {
        frozen_core: frozen,
        shift,
        evaluation,
        ..caspt2::Settings::default()
    }
}

fn evaluate(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    sector: Sector,
    settings: &caspt2::Settings,
) -> Report {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    caspt2::run_report(ctx, &reference, settings).expect("caspt2")
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}, difference {:e}",
        actual - expected
    );
}

fn report(name: &str, orbitals: usize, report: &Report, elapsed: std::time::Duration) {
    let (c, solve) = (&report.result, report.solve.as_ref().expect("iterations"));
    println!(
        "{name}, {orbitals} orbitals: E2 {:.10}, weight {:.4}, smallest denominator {:?}; {} \
         unknowns, {} iterations to {:.1e}, {} for the denominator; {elapsed:.2?}",
        c.correction,
        c.reference_weight,
        c.smallest_denominator,
        solve.unknowns,
        solve.iterations,
        solve.residual,
        solve.denominator_iterations,
    );
}

#[test]
fn with_no_active_orbital_it_is_mp2_in_forty_one_orbitals() {
    let ctx = Ctx::new();
    let System { mol, h } = augmented();
    assert_eq!(mol.nmo(), 41);
    let sector = Sector { alpha: 0, beta: 0 };
    let space = window(mol.occupied, 0, sector);
    let reference = Reference {
        hamiltonian: h,
        space: &space,
        sector,
    };
    let refused = caspt2::run(
        &ctx,
        &reference,
        &settings(Evaluation::Frame, 0, Shift::None),
    );
    assert!(
        refused.is_err(),
        "the frame holds {} orbitals",
        mrpt::FRAME_ORBITALS
    );
    for frozen in [0, 1] {
        let expected = mp2::run(
            &ctx,
            &mol.eri,
            &mol.coefficients,
            &mol.orbital_energies,
            mol.occupied,
            Mp2Settings {
                frozen_core: Some(frozen),
                ..Mp2Settings::default()
            },
        )
        .expect("mp2");
        let clock = std::time::Instant::now();
        let found = evaluate(
            &ctx,
            h,
            &space,
            sector,
            &settings(Evaluation::Factored, frozen, Shift::None),
        );
        report(
            "H2O/aug-cc-pVDZ, no active orbital",
            41,
            &found,
            clock.elapsed(),
        );
        let c = &found.result;
        close(c.reference_energy, mol.scf_electronic, 1e-9, "RHF energy");
        close(c.correction, expected.correlation, 1e-10, "MP2");
        close(c.classes[0], expected.correlation, 1e-10, "MP2 by class");
        // The single excitations vanish by Brillouin's theorem.
        assert!(c.classes[1..].iter().all(|e| e.abs() < 1e-13));
        // Canonical orbitals: nothing couples the label sets.
        assert!(found.solve.expect("iterations").iterations <= 2);
    }
}

/// Two systems that do not interact at all: every integral with indices on
/// both is zero. Each keeps its partition; the active orbitals of both are
/// the pair's.
fn beside(
    a: (&ActiveHamiltonian, &ActiveSpace),
    b: (&ActiveHamiltonian, &ActiveSpace),
) -> (ActiveHamiltonian, ActiveSpace) {
    let (na, nb) = (a.0.one_body.rows(), b.0.one_body.rows());
    let n = na + nb;
    let mut one_body = Matrix::square(n);
    let mut two_body = vec![0.0; n.pow(4)];
    for (part, offset, size) in [(a.0, 0, na), (b.0, na, nb)] {
        for p in 0..size {
            for q in 0..size {
                one_body.set(offset + p, offset + q, part.one_body.get(p, q));
                for r in 0..size {
                    for s in 0..size {
                        two_body
                            [(((offset + p) * n + offset + q) * n + offset + r) * n + offset + s] =
                            part.two_body[((p * size + q) * size + r) * size + s];
                    }
                }
            }
        }
    }
    let join = |first: &[usize], second: &[usize]| {
        first
            .iter()
            .copied()
            .chain(second.iter().map(|&p| na + p))
            .collect::<Vec<_>>()
    };
    (
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        },
        ActiveSpace {
            core: join(&a.1.core, &b.1.core),
            active: join(&a.1.active, &b.1.active),
            electrons: a.1.electrons + b.1.electrons,
        },
    )
}

#[test]
fn a_closed_shell_spectator_adds_exactly_its_mp2_energy() {
    let ctx = Ctx::new();
    // The molecule alone, by the frame: water in a minimal basis with
    // CAS(4,3) and its 1s frozen.
    let water = molecular(&ctx, &molecule(&water_atoms(), 0), "STO-3G");
    let h = orbital_hamiltonian(&ctx, &water.core, &water.eri, &water.coefficients);
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 3, sector);

    let neon = molecular(&ctx, &molecule(&[("Ne", [0.0; 3])], 0), "cc-pVTZ");
    let atom = orbital_hamiltonian(&ctx, &neon.core, &neon.eri, &neon.coefficients);
    let closed = window(neon.occupied, 0, Sector { alpha: 0, beta: 0 });
    let expected = mp2::run(
        &ctx,
        &neon.eri,
        &neon.coefficients,
        &neon.orbital_energies,
        neon.occupied,
        Mp2Settings {
            frozen_core: Some(0),
            ..Mp2Settings::default()
        },
    )
    .expect("mp2")
    .correlation;

    let (pair, together) = beside((&h, &space), (&atom, &closed));
    let orbitals = pair.one_body.rows();
    assert_eq!(orbitals, 37);
    let shift = Shift::None;
    let alone = evaluate(
        &ctx,
        &h,
        &space,
        sector,
        &settings(Evaluation::Frame, 1, shift),
    )
    .result;
    // The atom alone is beyond the frame's dense matrix too.
    let reference = Reference {
        hamiltonian: &atom,
        space: &closed,
        sector: Sector { alpha: 0, beta: 0 },
    };
    assert!(caspt2::run(&ctx, &reference, &settings(Evaluation::Frame, 0, shift)).is_err());
    let clock = std::time::Instant::now();
    let both = evaluate(
        &ctx,
        &pair,
        &together,
        sector,
        &settings(Evaluation::Factored, 1, shift),
    );
    report(
        "H2O CAS(4,3) beside Ne/cc-pVTZ",
        orbitals,
        &both,
        clock.elapsed(),
    );
    let both = both.result;
    println!(
        "Ne MP2 {expected:.10}; H2O alone {:.10}; together {:.10}",
        alone.correction, both.correction
    );
    close(
        both.reference_energy,
        alone.reference_energy + neon.scf_electronic,
        1e-8,
        "reference energy",
    );
    close(both.correction, alone.correction + expected, 1e-9, "pair");
    // The atom has no active orbital: everything it adds is two core
    // electrons to two external orbitals.
    for class in Class::ALL {
        let atom = if class == Class::TwoCoreTwoExternal {
            expected
        } else {
            0.0
        };
        close(
            both.classes[class.index()],
            alone.classes[class.index()] + atom,
            1e-9,
            class.label(),
        );
    }
    // The smallest denominator is the molecule's: the atom's are larger.
    close(
        both.smallest_denominator.expect("coupled"),
        alone.smallest_denominator.expect("coupled"),
        1e-7,
        "smallest denominator",
    );
}

fn bits(c: &Caspt2Result) -> Vec<u64> {
    let mut bits = vec![
        c.correction.to_bits(),
        c.first_order_norm.to_bits(),
        c.smallest_denominator.map_or(0, f64::to_bits),
    ];
    bits.extend(c.classes.iter().map(|e| e.to_bits()));
    bits
}

#[test]
fn the_energy_does_not_depend_on_the_orbitals_inside_the_core_and_the_external_space() {
    let ctx = Ctx::new();
    let System { mol, h } = augmented();
    let sector = Sector { alpha: 2, beta: 2 };
    let space = window(3, 4, sector);
    let all = settings(Evaluation::Factored, 1, Shift::None);
    let clock = std::time::Instant::now();
    let base = evaluate(&ctx, h, &space, sector, &all);
    report("H2O/aug-cc-pVDZ CAS(4,4)", 41, &base, clock.elapsed());
    let base = base.result;
    assert!(base.classes.iter().all(|&e| e < 0.0));
    assert!(
        base.retained > 4096,
        "more than the frame's dense matrix holds"
    );

    // Orbitals mixed inside the correlated core and inside the external
    // space.
    let turned = rotated(
        &rotated(&rotated(&mol.coefficients, 1, 2, 0.61), 9, 20, -0.27),
        7,
        40,
        1.1,
    );
    let turned = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &turned);
    let other = evaluate(&ctx, &turned, &space, sector, &all).result;
    close(other.correction, base.correction, 1e-9, "rotated");
    for class in Class::ALL {
        close(
            other.classes[class.index()],
            base.classes[class.index()],
            1e-9,
            class.label(),
        );
    }
    close(other.first_order_norm, base.first_order_norm, 1e-9, "norm");
    close(
        other.smallest_denominator.expect("coupled"),
        base.smallest_denominator.expect("coupled"),
        1e-7,
        "smallest denominator",
    );
    assert_eq!(other.retained, base.retained);

    // A rotation between the spaces — a core orbital with a weakly
    // occupied active one — changes the reference and the energy.
    let across = rotated(&mol.coefficients, 2, 6, 0.2);
    let across = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &across);
    let across = evaluate(&ctx, &across, &space, sector, &all).result;
    assert!((across.correction - base.correction).abs() > 1e-5);

    // The same bits on one, two and eight threads.
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| bits(&evaluate(&ctx, h, &space, sector, &all).result))
    };
    let one = on(1);
    for threads in [2, 8] {
        assert_eq!(on(threads), one, "{threads} threads");
    }
}

/// H2 at the given bond length with CASSCF(2,2) orbitals.
fn hydrogen(ctx: &Ctx, bond: f64, basis: &str) -> (ActiveHamiltonian, ActiveSpace) {
    let atoms = [("H", [0.0; 3]), ("H", [0.0, 0.0, bond])];
    let mol = molecular(ctx, &molecule(&atoms, 0), basis);
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2,
        nuclear_repulsion: mol.nuclear,
    };
    let settings = casscf::Settings {
        energy_tolerance: 1e-12,
        gradient_tolerance: 1e-9,
        ..casscf::Settings::default()
    };
    let result = casscf::run(ctx, &reference, &space, SINGLET_PAIR, settings).expect("casscf");
    (result.orbital_hamiltonian, result.space)
}

/// `E2(A + B) − E2(A) − E2(B)` for two hydrogen molecules that do not
/// interact, as one CAS(4,4).
fn deviation(ctx: &Ctx, basis: &str, evaluation: Evaluation) -> (f64, usize) {
    let (stretched, short) = (hydrogen(ctx, 2.6, basis), hydrogen(ctx, 1.4, basis));
    let plain = settings(evaluation, 0, Shift::None);
    let alone = |part: &(ActiveHamiltonian, ActiveSpace)| {
        evaluate(ctx, &part.0, &part.1, SINGLET_PAIR, &plain)
            .result
            .correction
    };
    let (pair, together) = beside((&stretched.0, &stretched.1), (&short.0, &short.1));
    let sector = Sector { alpha: 2, beta: 2 };
    let both = evaluate(ctx, &pair, &together, sector, &plain)
        .result
        .correction;
    (
        both - alone(&stretched) - alone(&short),
        pair.one_body.rows(),
    )
}

#[test]
fn the_size_consistency_deviation_keeps_its_sign_and_order_above_the_frame() {
    let ctx = Ctx::new();
    // Where the frame runs, the two evaluations measure the same defect.
    let (frame, orbitals) = deviation(&ctx, "6-31G", Evaluation::Frame);
    let (factored, _) = deviation(&ctx, "6-31G", Evaluation::Factored);
    println!("two H2 in 6-31G, {orbitals} orbitals: {frame:.3e} (frame), {factored:.3e}");
    close(factored, frame, 1e-9, "the deviation by both evaluations");
    assert!(frame < 0.0 && frame > -1e-5, "{frame:e}");
    // Above it: the same sign and the same small order.
    let (large, orbitals) = deviation(&ctx, "aug-cc-pVDZ", Evaluation::Factored);
    println!("two H2 in aug-cc-pVDZ, {orbitals} orbitals: {large:.3e}");
    assert!(orbitals > mrpt::FRAME_ORBITALS);
    assert!(large < 0.0, "{large:e}");
    assert!(large.abs() < 30.0 * frame.abs() && large.abs() > frame.abs() / 30.0);
}
